"""
Exercise 30: Mixture-of-Experts Transformer
============================================

Build a Mixtral-style sparse MoE transformer from scratch.

MoE replaces the dense FFN in each transformer block with a sparse routing
layer that dispatches each token to only the top-K of N expert FFNs.
This gives the model N times more parameters while only activating a
fraction per forward pass — dramatically improving the parameter/FLOP ratio.

Architectural strengths:
    - Scale parameters independently of compute (e.g., 8x7B = 47B params, ~13B active)
    - Each expert can specialise on different domains or token patterns
    - Training throughput close to the dense "active parameter" equivalent
    - Load-balancing loss prevents expert collapse

Compared to the dense decoder-only transformer (Exercise 29):
    - Same attention layers — MoE only replaces the FFN
    - Higher total parameter count for the same inference compute
    - Requires careful routing to prevent expert load imbalance
    - Memory footprint grows with total params (all experts are stored)

This exercise builds on Exercise 19 (MoE components). Here you will
assemble those components into a full transformer model and add
capacity-constrained routing used in practice.

Components you will implement:
    1. MoEFeedForward        — sparse FFN with routing, experts, and aux loss
    2. MoETransformerBlock   — pre-norm block with MoE FFN replacing dense FFN
    3. MoETransformer        — full model: embeddings + blocks + LM head

Dependencies: torch
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ---------------------------------------------------------------------------
# PROVIDED helpers — do NOT modify
# ---------------------------------------------------------------------------

def _precompute_rope_frequencies(
    d_head: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cos/sin tables. (Same as Exercise 29.)"""
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)
    cos = torch.cos(angles).repeat(1, 2)
    sin = torch.sin(angles).repeat(1, 2)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to a tensor. (Same as Exercise 29.)"""
    d_half = x.shape[-1] // 2
    x_rotated = torch.cat([-x[..., d_half:], x[..., :d_half]], dim=-1)
    cos = cos[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    sin = sin[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    return x * cos + x_rotated * sin


class _CausalSelfAttention(nn.Module):
    """Causal self-attention — PROVIDED, identical to Exercise 29's solution."""

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 2048):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        cos, sin = _precompute_rope_frequencies(self.d_head, max_seq_len)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer("mask", mask.view(1, 1, max_seq_len, max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q = self.W_q(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, self.cos, self.sin)
        k = _apply_rope(k, self.cos, self.sin)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(self.mask[:, :, :S, :S] == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)
        return self.W_o(out)


class ExpertFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.up(x)) * self.gate(x))

class MoEFeedForward(nn.Module):
    """Sparse Mixture-of-Experts feed-forward layer.

    Replaces the dense FFN in a standard transformer block.  Each token is
    routed to its top-K experts; the weighted sum of expert outputs forms
    the layer output.

    Pipeline:
        1. Router linear (d_model -> num_experts) produces logits per token.
        2. Softmax + top-K selection gives gate weights and expert indices.
        3. Re-normalise top-K gate weights so they sum to 1 per token.
        4. For each expert, gather its assigned tokens, run the expert FFN,
           multiply by the gate weight, and scatter-add back.
        5. Compute the auxiliary load-balancing loss.

    Each expert is a SwiGLU FFN:  W_down( SiLU(W_gate(x)) * W_up(x) )
    with bias=False everywhere.

    Attributes to create:
        router:  nn.Linear(d_model, num_experts, bias=False)
        experts: nn.ModuleList of num_experts expert FFN modules
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
    ):
        """Initialise the MoE feed-forward layer.

        Create:
            - self.num_experts, self.top_k (store for use in forward)
            - self.router: nn.Linear(d_model, num_experts, bias=False)
            - self.experts: nn.ModuleList of num_experts SwiGLU FFN modules.
              Each expert has three bias-free linear layers:
                  W_gate: d_model -> d_ff
                  W_up:   d_model -> d_ff
                  W_down: d_ff -> d_model

        For each expert, you can use nn.Sequential or a small nn.Module.
        A simple approach: store W_gate, W_up, W_down as attributes in a
        helper module whose forward is: W_down(silu(W_gate(x)) * W_up(x))

        Args:
            d_model: Model dimension.
            d_ff: Expert intermediate dimension.
            num_experts: Total number of expert networks.
            top_k: Experts activated per token (typically 2).
        """
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the MoE feed-forward layer.

        Steps:
            1. Flatten x to (T, d_model) where T = batch * seq_len.
               Record original shape for reshaping later.
            2. Compute router logits: router(x_flat) -> (T, num_experts)
            3. Apply softmax over expert dim to get probabilities.
            4. Select top-K: use torch.topk to get gate weights and indices.
            5. Re-normalise gate weights so they sum to 1 per token.
            6. Allocate output buffer of zeros: (T, d_model)
            7. For each expert i in range(num_experts):
                a. Find tokens assigned to expert i:
                   token_ids, topk_pos = (expert_indices == i).nonzero(as_tuple=True)
                b. If no tokens, skip.
                c. Run expert i on x_flat[token_ids].
                d. Get the corresponding gate weights:
                   weights = gate_weights[token_ids, topk_pos].unsqueeze(-1)
                e. Scatter-add: output.index_add_(0, token_ids, weights * expert_out)
            8. Compute load-balancing auxiliary loss:
                f_i = fraction of token-assignments to expert i
                P_i = mean softmax prob for expert i
                aux_loss = num_experts * sum(f_i * P_i)
            9. Reshape output back to original shape.
            10. Return (output, aux_loss).

        Args:
            x: (batch, seq_len, d_model) or (T, d_model)

        Returns:
            output: same shape as x
            aux_loss: scalar load-balancing loss
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x_flat = x.view(-1, x.shape[-1])
        else:
            x_flat = x
        # x is K, d_model
        router_logits = self.router(x_flat) # K,d_model -> K, num_experts
        probs = F.softmax(router_logits, dim=-1)
        gate_weights, expert_indices = torch.topk(probs, k=self.top_k, dim=-1) # (K, top_k) value of experts chosen, index they were at. do we need both?
        gate_weights = gate_weights / gate_weights.sum(dim=-1, keepdim=True) # (K, topk) normalize
        # route them to the chosen experts
        output = torch.zeros_like(x_flat)
        for i in range(self.num_experts):
            token_ids, topk_pos = (expert_indices == i).nonzero(as_tuple=True) # k, topk, route only to chosen experts
            if token_ids.numel() == 0:
                continue
            expert_out = self.experts[i](x_flat[token_ids]) # num_tokens, D
            weights = gate_weights[token_ids, topk_pos].unsqueeze(-1) # num_tokens,
            output.index_add_(0, token_ids, weights * expert_out)
            
        # load-balancing loss
        flat_indices = expert_indices.view(-1)
        one_hot = F.one_hot(flat_indices, num_classes=self.num_experts).float()
        f = one_hot.mean(dim=0)
        P = probs.mean(dim=0)
        aux_loss = self.num_experts * (f * P).sum()
        output = output.view(orig_shape)
        return output, aux_loss


class MoETransformerBlock(nn.Module):
    """Pre-norm transformer block with MoE FFN.

    Identical to a standard decoder block except the dense FFN is replaced
    by MoEFeedForward. The attention layer is unchanged.

    Architecture:
        x = x + Attention(RMSNorm(x))
        moe_out, aux_loss = MoEFFN(RMSNorm(x))
        x = x + moe_out
        return x, aux_loss
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
        max_seq_len: int = 2048,
    ):
        """Initialize the MoE transformer block.

        Create:
            - attn_norm: nn.RMSNorm(d_model)
            - attn: _CausalSelfAttention(d_model, num_heads, max_seq_len)
            - ffn_norm: nn.RMSNorm(d_model)
            - ffn: MoEFeedForward(d_model, d_ff, num_experts, top_k)

        Args:
            d_model: Model dimension.
            num_heads: Number of attention heads.
            d_ff: Expert intermediate dimension.
            num_experts: Number of expert networks.
            top_k: Experts activated per token.
            max_seq_len: Maximum sequence length.
        """
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, num_heads, max_seq_len)
        self.ffn_norm = nn.RMSNorm(d_model)
        self.ffn = MoEFeedForward(d_model, d_ff, num_experts, top_k)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with pre-norm residuals.

        Compute:
            x = x + self.attn(self.attn_norm(x))
            moe_out, aux_loss = self.ffn(self.ffn_norm(x))
            x = x + moe_out
            return x, aux_loss

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
            aux_loss: scalar load-balancing loss from this block
        """
        x = x + self.attn(self.attn_norm(x))
        moe_out, aux_loss = self.ffn(self.ffn_norm(x))
        x = x + moe_out
        return x, aux_loss


class MoETransformer(nn.Module):
    """Full Mixture-of-Experts transformer language model (Mixtral-style).

    Architecture:
        1. Token embedding: nn.Embedding(vocab_size, d_model)
        2. N x MoETransformerBlock
        3. Final RMSNorm
        4. LM head: Linear(d_model, vocab_size, bias=False) — weight-tied

    The total auxiliary loss is the sum of aux losses from all blocks.

    Key difference from Exercise 29's dense model: the FFN in every block
    is sparse — each token only activates top_k of num_experts FFNs.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
        max_seq_len: int = 2048,
    ):
        """Initialize the MoE transformer.

        Create:
            - embedding: nn.Embedding(vocab_size, d_model)
            - layers: nn.ModuleList of num_layers MoETransformerBlocks
            - norm: nn.RMSNorm(d_model)
            - lm_head: nn.Linear(d_model, vocab_size, bias=False)

        Tie weights: self.lm_head.weight = self.embedding.weight

        Args:
            vocab_size: Vocabulary size.
            d_model: Model dimension.
            num_heads: Attention heads per layer.
            num_layers: Number of MoE transformer blocks.
            d_ff: Expert intermediate dimension.
            num_experts: Number of experts per MoE layer.
            top_k: Experts activated per token.
            max_seq_len: Maximum sequence length.
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(MoETransformerBlock(d_model, num_heads, d_ff, num_experts, top_k, max_seq_len) for _ in range(num_layers))
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: tokens in, (logits, total_aux_loss) out.

        Steps:
            1. Embed tokens
            2. Pass through each MoE block, accumulating aux_loss
            3. Apply final norm
            4. Project to vocab logits

        Args:
            input_ids: (batch, seq_len) integer token IDs

        Returns:
            logits: (batch, seq_len, vocab_size)
            total_aux_loss: scalar sum of all blocks' aux losses
        """
        x = self.embedding(input_ids)
        aux_loss = 0
        for layer in self.layers:
            x, loss = layer(x)
            aux_loss += loss
        x = self.lm_head(self.norm(x))
        return x, aux_loss
