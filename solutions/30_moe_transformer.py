"""Solution for Exercise 30: MoE Transformer."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def _precompute_rope_frequencies(
    d_head: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)
    cos = torch.cos(angles).repeat(1, 2)
    sin = torch.sin(angles).repeat(1, 2)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d_half = x.shape[-1] // 2
    x_rotated = torch.cat([-x[..., d_half:], x[..., :d_half]], dim=-1)
    cos = cos[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    sin = sin[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    return x * cos + x_rotated * sin


class _CausalSelfAttention(nn.Module):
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


class _ExpertFFN(nn.Module):
    """Single SwiGLU expert."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)
        self.W_up = nn.Linear(d_model, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_down(F.silu(self.W_gate(x)) * self.W_up(x))


class MoEFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([
            _ExpertFFN(d_model, d_ff) for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        if x.dim() == 3:
            x_flat = x.view(-1, x.shape[-1])
        else:
            x_flat = x

        T, D = x_flat.shape
        router_logits = self.router(x_flat)
        probs = F.softmax(router_logits, dim=-1)
        gate_weights, expert_indices = torch.topk(probs, self.top_k, dim=-1)
        gate_weights = gate_weights / gate_weights.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(x_flat)
        for i in range(self.num_experts):
            token_ids, topk_pos = (expert_indices == i).nonzero(as_tuple=True)
            if token_ids.numel() == 0:
                continue
            expert_out = self.experts[i](x_flat[token_ids])
            weights = gate_weights[token_ids, topk_pos].unsqueeze(-1)
            output.index_add_(0, token_ids, weights * expert_out)

        # Load-balancing loss
        flat_indices = expert_indices.view(-1)
        one_hot = F.one_hot(flat_indices, self.num_experts).float()
        f = one_hot.mean(dim=0)
        P = probs.mean(dim=0)
        aux_loss = self.num_experts * (f * P).sum()

        output = output.view(orig_shape)
        return output, aux_loss


class MoETransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 num_experts: int, top_k: int = 2, max_seq_len: int = 2048):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, num_heads, max_seq_len)
        self.ffn_norm = nn.RMSNorm(d_model)
        self.ffn = MoEFeedForward(d_model, d_ff, num_experts, top_k)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.attn_norm(x))
        moe_out, aux_loss = self.ffn(self.ffn_norm(x))
        x = x + moe_out
        return x, aux_loss


class MoETransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int,
                 num_layers: int, d_ff: int, num_experts: int,
                 top_k: int = 2, max_seq_len: int = 2048):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            MoETransformerBlock(d_model, num_heads, d_ff, num_experts, top_k, max_seq_len)
            for _ in range(num_layers)
        ])
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embedding(input_ids)
        total_aux_loss = torch.tensor(0.0, device=x.device)
        for layer in self.layers:
            x, aux_loss = layer(x)
            total_aux_loss = total_aux_loss + aux_loss
        x = self.norm(x)
        return self.lm_head(x), total_aux_loss
