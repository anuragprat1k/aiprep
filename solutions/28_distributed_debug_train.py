"""
Solution for Exercise 28: Distributed Model Debug & Train
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

# Import shared types from the exercise module
import sys, importlib
_proj = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _proj not in sys.path:
    sys.path.insert(0, _proj)
_spec = importlib.util.spec_from_file_location(
    "ex28", os.path.join(_proj, "exercises", "28_distributed_debug_train", "exercise.py"),
    submodule_search_locations=[os.path.join(_proj, "exercises", "28_distributed_debug_train")],
)
_ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex)
GPTConfig = _ex.GPTConfig
SortingDataset = _ex.SortingDataset


# =============================================================================
# PART A — Fixed model components
# =============================================================================


class FixedCausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 32):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # FIX 1: scale by 1/sqrt(d_k)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # FIX 2: mask future tokens (causal_mask is True for future positions)
        attn = attn.masked_fill(self.causal_mask[:T, :T], float("-inf"))

        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FixedTransformerBlock(nn.Module):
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
        # FIX 3: residual connections on both sub-layers
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class FixedGPT(nn.Module):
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
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


# =============================================================================
# PART B — Fixed distributed training loop
# =============================================================================


def train_worker(rank, world_size, port, results, num_epochs=20):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    try:
        torch.manual_seed(42)
        cfg = GPTConfig()
        model = FixedGPT(cfg)

        # FIX 4: wrap in DDP for gradient synchronization
        model = DDP(model)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        dataset = SortingDataset()

        # FIX 5: use DistributedSampler for data sharding
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        loader = DataLoader(dataset, batch_size=32, sampler=sampler)

        final_loss = float("inf")
        for epoch in range(num_epochs):
            # FIX 6: set epoch for proper shuffling each epoch
            sampler.set_epoch(epoch)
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
