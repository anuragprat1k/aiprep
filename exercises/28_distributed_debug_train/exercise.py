"""
Exercise 28: Distributed Model Debug & Train
=============================================

NVIDIA-style coding challenge: you receive a buggy GPT model and a broken
distributed training script. Debug the architecture, fix the distributed
setup, and train to convergence on a synthetic task.

This uses REAL torch.distributed with gloo backend and torch.multiprocessing
— no simulated collectives, no list-of-shards tricks. Each rank is a real
OS process with its own copy of the model, communicating through actual
collective operations.

SCENARIO:
    A junior engineer wrote a small causal language model and a distributed
    training script to sort short integer sequences. The model has 3
    architectural bugs that prevent learning, and the distributed setup has
    3 bugs that break multi-GPU training correctness.

    Your task:
      Part A — Fix the model (implement FixedGPT and its sub-modules)
      Part B — Fix the distributed training loop (implement train_worker)
      Part C — Verify convergence: loss < 2.5 within 20 epochs on 2 ranks

TASK — Sequence Sorting:
    Input:  [7, 2, 9, 3, SEP, ?, ?, ?, ?]
    Target: [2, 9, 3, SEP, 2, 3, 7, 9, EOS]

    The model sees unsorted tokens, a SEP, then must autoregressively
    predict the sorted sequence. A working model easily memorizes 512
    short sequences.

MODEL BUGS (read BuggyGPT below, find all 3):
    Bug 1 — Attention scores are not scaled by 1/sqrt(d_k). This causes
             softmax to saturate, producing near-one-hot attention weights
             and killing gradient flow.

    Bug 2 — The causal mask is INVERTED: it masks past tokens and exposes
             future tokens. The model can cheat by looking ahead, but the
             resulting representations are useless for autoregressive
             generation. (tril vs triu, or wrong boolean sense.)

    Bug 3 — Residual (skip) connections are missing in TransformerBlock.
             Both the attention and MLP sub-layers overwrite x instead of
             adding to it. Without residuals, gradients vanish in any
             network deeper than ~2 layers.

DISTRIBUTED BUGS (read buggy_train_worker below, find all 3):
    Bug 4 — The model is never wrapped in DistributedDataParallel, so
             each rank trains independently with NO gradient sync.
             Parameters diverge immediately.

    Bug 5 — A plain DataLoader is used instead of DistributedSampler.
             Every rank sees the same data in the same order — there is
             no actual data parallelism, just redundant computation.

    Bug 6 — set_epoch() is never called on the sampler, so shuffling
             is identical every epoch (the sampler uses epoch as its
             random seed).

Dependencies: torch
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from dataclasses import dataclass


# =============================================================================
# SYNTHETIC DATASET — provided, do NOT modify
# =============================================================================

@dataclass
class GPTConfig:
    vocab_size: int = 34     # 0-31 data tokens + SEP(32) + EOS(33)
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    max_seq_len: int = 32
    sep_token: int = 32
    eos_token: int = 33


class SortingDataset(Dataset):
    """Synthetic task: sort a short integer sequence.

    Each sample is a full sequence:
        [unsorted_0, ..., unsorted_{n-1}, SEP, sorted_0, ..., sorted_{n-1}, EOS]

    For autoregressive training:
        input_ids = full[:-1]
        labels    = full[1:]

    The model must learn to copy the sorted order after seeing SEP.
    With 512 samples of length-6 sequences from a vocab of 32, a 3-layer
    64-dim GPT can memorize this in <15 epochs with lr=3e-4.
    """

    def __init__(
        self,
        num_samples: int = 512,
        seq_len: int = 6,
        num_tokens: int = 32,
        seed: int = 42,
    ):
        super().__init__()
        self.cfg = GPTConfig()
        gen = torch.Generator().manual_seed(seed)
        self.samples = []
        for _ in range(num_samples):
            unsorted = torch.randint(0, num_tokens, (seq_len,), generator=gen)
            sorted_seq = torch.sort(unsorted).values
            full = torch.cat([
                unsorted,
                torch.tensor([self.cfg.sep_token]),
                sorted_seq,
                torch.tensor([self.cfg.eos_token]),
            ])
            self.samples.append(full)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]
        return {"input_ids": seq[:-1], "labels": seq[1:]}


# =============================================================================
# BUGGY MODEL — read carefully, then implement the fixed version below
# =============================================================================

class BuggyCausalSelfAttention(nn.Module):
    """Multi-head causal self-attention — CONTAINS 2 BUGS."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 32):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # Causal mask: True = masked position
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # ---- BUG 1: missing / math.sqrt(self.head_dim) ----
        attn = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        # ---- BUG 2: mask is NEGATED — ~self.causal_mask exposes future ----
        attn = attn.masked_fill(self.causal_mask[:T, :T], float("-inf"))

        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class BuggyTransformerBlock(nn.Module):
    """Pre-norm transformer block — CONTAINS 1 BUG."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = BuggyCausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ---- BUG 3: missing residual connections on BOTH sub-layers ----
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class BuggyGPT(nn.Module):
    """Small GPT for the sorting task — CONTAINS ALL 3 BUGS above."""

    def __init__(self, cfg: GPTConfig = GPTConfig()):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [BuggyTransformerBlock(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


# =============================================================================
# BUGGY DISTRIBUTED TRAINING — read carefully, find the 3 distributed bugs
# =============================================================================

def buggy_train_worker(rank, world_size, port, results, num_epochs=10):
    """Per-rank training function — CONTAINS 3 DISTRIBUTED BUGS.

    This function is called via mp.spawn / mp.Process for each rank.
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    try:
        torch.manual_seed(42)
        cfg = GPTConfig()
        model = BuggyGPT(cfg)

        # ---- BUG 4: model never wrapped in DDP — no gradient sync ----
        # (should be: model = DDP(model) )
        model = DDP(model)

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        dataset = SortingDataset()

        # ---- BUG 5: no DistributedSampler — all ranks see same data ----
        loader = DataLoader(dataset, batch_size=32, shuffle=True, sampler=DistributedSampler(dataset))

        final_loss = float("inf")
        for epoch in range(num_epochs):
            # ---- BUG 6: sampler.set_epoch(epoch) never called ----
            loader.sampler.set_epoch(epoch)
            model.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch in loader:
                optimizer.zero_grad()
                logits = model(batch["input_ids"])
                loss = F.cross_entropy(
                    logits.view(-1, cfg.vocab_size), batch["labels"].view(-1)
                )
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            final_loss = epoch_loss / max(n_batches, 1)

        results[rank] = final_loss
    finally:
        dist.destroy_process_group()


# =============================================================================
# PART A — Implement the FIXED model components
# =============================================================================


class FixedCausalSelfAttention(nn.Module):
    """Multi-head causal self-attention — FIXED version.

    Fix the 2 attention bugs from BuggyCausalSelfAttention:
      1. Scale attention scores by 1/sqrt(head_dim) before masking/softmax.
      2. Apply the causal mask correctly: mask FUTURE tokens (positions > current),
         not past tokens. The mask buffer uses triu(diagonal=1) which gives True
         for future positions — masked_fill those with -inf.

    Architecture (identical to buggy version except for the 2 fixes):
        - Combined QKV projection: Linear(d_model, 3*d_model)
        - Reshape to (B, n_heads, T, head_dim)
        - Scaled dot-product attention with causal mask
        - Output projection: Linear(d_model, d_model)

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
        max_seq_len: Maximum sequence length for the causal mask buffer.
    """

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 32):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            (B, T, d_model)
        """
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)   
        attn = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        attn = attn.masked_fill(self.causal_mask[:T, :T], float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FixedTransformerBlock(nn.Module):
    """Pre-norm transformer block — FIXED version.

    Fix bug 3: add residual connections on BOTH sub-layers.

    Correct forward:
        x = x + attn(ln1(x))     # residual around attention
        x = x + mlp(ln2(x))      # residual around MLP
        return x

    Uses FixedCausalSelfAttention internally.

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
    """

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = FixedCausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            (B, T, d_model)
        """
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class FixedGPT(nn.Module):
    """Small GPT for the sorting task — FIXED version.

    Assembles the fixed sub-modules into a working autoregressive LM.

    Architecture:
        1. Token embedding + positional embedding (learned)
        2. N transformer blocks (FixedTransformerBlock)
        3. Final LayerNorm
        4. Linear head projecting to vocab_size

    Args:
        cfg: GPTConfig with model hyperparameters.
    """

    def __init__(self, cfg: GPTConfig = GPTConfig()):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [FixedTransformerBlock(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (B, T) integer token ids.
        Returns:
            logits: (B, T, vocab_size)
        """
        B, T = input_ids.shape
        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


# =============================================================================
# PART B — Implement the FIXED distributed training loop
# =============================================================================


def train_worker(
    rank: int,
    world_size: int,
    port: int,
    results: dict,
    num_epochs: int = 20,
):
    """Correct per-rank distributed training function.

    This function is spawned once per rank via mp.Process. It must:

    1. Initialize the gloo process group (MASTER_ADDR=localhost, MASTER_PORT=port)
    2. Set torch.manual_seed(42) so all ranks start with identical weights
    3. Create FixedGPT and wrap it in DistributedDataParallel
    4. Create SortingDataset and a DataLoader with DistributedSampler
    5. For each epoch:
       a. Call sampler.set_epoch(epoch) for proper shuffling
       b. Standard training loop: zero_grad → forward → cross_entropy → backward → step
       Use AdamW with lr=1e-3 and batch_size=32.
    6. Store the final epoch's average loss in results[rank]
    7. Destroy the process group in a finally block

    Args:
        rank: This process's rank (0 to world_size-1).
        world_size: Total number of processes.
        port: Port for the rendezvous server.
        results: Shared dict (from mp.Manager) to store results.
        num_epochs: Number of training epochs.
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group(backend='gloo', rank=rank, world_size=world_size)
    
    try:
        torch.manual_seed(42)
        model = DDP(FixedGPT(GPTConfig()))
        dataset = SortingDataset()
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        loader = DataLoader(dataset, batch_size=32, sampler=sampler)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model.train()
        for epoch in range(num_epochs):
            loader.sampler.set_epoch(epoch)
            epoch_loss, num_batches = 0, 0
            for batch in loader:
                optimizer.zero_grad()
                logits = model(batch['input_ids'])
                loss = F.cross_entropy(logits.view(-1, model.module.cfg.vocab_size), batch['labels'].view(-1))
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                num_batches += 1
            final_loss = epoch_loss / num_batches  
        results[rank] = final_loss
    finally:
        dist.destroy_process_group()
