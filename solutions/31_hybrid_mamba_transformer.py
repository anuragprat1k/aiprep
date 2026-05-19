"""Solution for Exercise 31: Hybrid Mamba-Transformer."""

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


class _SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: Optional[int] = None):
        super().__init__()
        if d_ff is None:
            d_ff = int(8 / 3 * d_model)
            d_ff = ((d_ff + 63) // 64) * 64
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)
        self.W_up = nn.Linear(d_model, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_down(F.silu(self.W_gate(x)) * self.W_up(x))


class _AttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: Optional[int] = None,
                 max_seq_len: int = 2048):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, num_heads, max_seq_len)
        self.ffn_norm = nn.RMSNorm(d_model)
        self.ffn = _SwiGLUFeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class SelectiveSSM(nn.Module):
    def __init__(self, d_inner: int, d_state: int = 16):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1).float())
            .unsqueeze(0).repeat(d_inner, 1)
        )
        self.B_proj = nn.Linear(d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(d_inner, d_state, bias=False)
        self.dt_proj = nn.Linear(d_inner, d_inner, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_batch, S, D = x.shape

        B = self.B_proj(x)                        # (batch, seq, d_state)
        C = self.C_proj(x)                        # (batch, seq, d_state)
        dt = F.softplus(self.dt_proj(x))           # (batch, seq, d_inner)

        A = -torch.exp(self.A_log)                 # (d_inner, d_state)

        h = torch.zeros(B_batch, D, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(S):
            dt_t = dt[:, t]                        # (batch, d_inner)
            A_bar = torch.exp(dt_t.unsqueeze(-1) * A)  # (batch, d_inner, d_state)
            B_bar = dt_t.unsqueeze(-1) * B[:, t].unsqueeze(1)  # (batch, d_inner, d_state)
            h = A_bar * h + B_bar * x[:, t].unsqueeze(-1)  # (batch, d_inner, d_state)
            y_t = (h * C[:, t].unsqueeze(1)).sum(-1)   # (batch, d_inner)
            ys.append(y_t)

        return torch.stack(ys, dim=1)              # (batch, seq, d_inner)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_inner: Optional[int] = None,
                 d_state: int = 16, conv_kernel: int = 4):
        super().__init__()
        if d_inner is None:
            d_inner = 2 * d_model
        self.d_inner = d_inner
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=conv_kernel,
            padding=conv_kernel - 1, groups=d_inner, bias=True,
        )
        self.ssm = SelectiveSSM(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.norm = nn.RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        S = x.shape[1]
        xz = self.in_proj(x)
        x_ssm, z = xz.chunk(2, dim=-1)

        x_ssm = x_ssm.transpose(1, 2)
        x_ssm = self.conv1d(x_ssm)
        x_ssm = x_ssm[:, :, :S]
        x_ssm = x_ssm.transpose(1, 2)
        x_ssm = F.silu(x_ssm)
        x_ssm = self.ssm(x_ssm)

        z = F.silu(z)
        output = self.out_proj(x_ssm * z)
        return residual + output


class HybridMambaTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: Optional[int] = None,
        d_state: int = 16,
        attn_period: int = 4,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        layers = []
        for i in range(num_layers):
            if (i + 1) % attn_period == 0:
                layers.append(_AttentionBlock(d_model, num_heads, d_ff, max_seq_len))
            else:
                layers.append(MambaBlock(d_model, d_state=d_state))
        self.layers = nn.ModuleList(layers)
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.lm_head(x)
