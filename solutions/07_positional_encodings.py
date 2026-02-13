"""
Solution 07: Positional Encodings
"""

import math
import torch
import torch.nn as nn


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:
    """Compute sinusoidal positional encodings."""
    pe = torch.zeros(max_len, d_model)

    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
    # Compute the division term: exp(-2i/d_model * log(10000))
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
    )  # (d_model // 2,)

    # Apply sin to even indices, cos to odd indices
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)

    return pe


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE)."""

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
    ):
        super().__init__()
        # Compute inverse frequencies: theta_i = 1 / (base ^ (2i / dim))
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)
        )  # (dim // 2,)
        self.register_buffer("inv_freq", inv_freq)

        # Precompute cos and sin for all positions
        positions = torch.arange(0, max_seq_len, dtype=torch.float)  # (max_seq_len,)
        freqs = torch.outer(positions, inv_freq)  # (max_seq_len, dim // 2)
        self.register_buffer("cos_cached", freqs.cos())
        self.register_buffer("sin_cached", freqs.sin())

    def forward(
        self,
        x: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return precomputed cos and sin for the given sequence length."""
        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to query and key tensors."""
    # cos, sin: (seq_len, dim//2) -> broadcast to (1, 1, seq_len, dim//2)
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, dim//2)
    sin = sin.unsqueeze(0).unsqueeze(0)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        # Split into even and odd components
        x_even = x[..., 0::2]  # (..., dim//2)
        x_odd = x[..., 1::2]   # (..., dim//2)

        # Apply rotation
        x_rotated_even = x_even * cos - x_odd * sin
        x_rotated_odd = x_even * sin + x_odd * cos

        # Interleave back
        # Stack along last dim then reshape
        x_out = torch.stack((x_rotated_even, x_rotated_odd), dim=-1)
        return x_out.flatten(-2)  # (..., dim)

    return _rotate(q), _rotate(k)
