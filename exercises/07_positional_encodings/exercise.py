"""
Exercise 07: Positional Encodings
=================================

Implement positional encoding schemes used in transformer models.
Without positional information, transformers are permutation-invariant —
they cannot distinguish between different orderings of the same tokens.

Understanding positional encodings is critical for:
- Knowing why transformers need position information at all
- Understanding the tradeoffs between learned vs fixed encodings
- Understanding RoPE (used in LLaMA, Mistral, etc.) which enables
  length generalization and encodes RELATIVE position in attention scores

Key concepts:
- Sinusoidal PE: Original transformer, fixed, absolute positions
- Rotary PE (RoPE): Encodes relative position through rotation matrices,
  applied to Q and K so that dot(q_m, k_n) depends only on (m - n)

Dependencies: torch, math
"""

import math
import torch
import torch.nn as nn


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:
    """Compute sinusoidal positional encodings (Vaswani et al., 2017).

    The positional encoding for position `pos` and dimension `i` is:
        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    This gives each position a unique encoding, and the encoding of
    nearby positions are similar (useful for the model to learn
    relative positions).

    Implementation hint:
        1. Create a (max_len, 1) tensor of positions: [0, 1, 2, ..., max_len-1]
        2. Create a (1, d_model//2) tensor of dimension indices
        3. Compute the division terms: 10000^(2i/d_model)
           Equivalently: exp(-2i/d_model * log(10000))
        4. Multiply positions by the inverse frequency terms
        5. Apply sin to even dimensions, cos to odd dimensions
        6. Interleave or concatenate to form the final (max_len, d_model) tensor

    Args:
        max_len: Maximum sequence length.
        d_model: Model embedding dimension. Must be even.

    Returns:
        Positional encoding tensor of shape (max_len, d_model).
    """
    inv_freq = 1 / (10000 ** (torch.arange(0, d_model, 2) / d_model))
    positions = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)
    angle_rates = positions * inv_freq  # (max_len, d_model//2)
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(angle_rates)  # Even dimensions
    pe[:, 1::2] = torch.cos(angle_rates)  # Odd dimensions
    return pe


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) from Su et al., 2021.

    RoPE encodes position information by rotating query and key vectors.
    The key insight is that when you compute dot(q_m, k_n), the result
    depends only on the RELATIVE position (m - n), not the absolute
    positions m and n individually.

    How it works:
        - Pair up consecutive dimensions: (x0, x1), (x2, x3), ...
        - For each pair at position m, apply a 2D rotation by angle m * theta_i
        - theta_i = 1 / (base ^ (2i / dim)) where i is the pair index

    The rotation for pair i at position m:
        [cos(m * theta_i)  -sin(m * theta_i)] [x_{2i}  ]
        [sin(m * theta_i)   cos(m * theta_i)] [x_{2i+1}]

    This module precomputes cos and sin values. The actual rotation is
    applied by apply_rotary_pos_emb().
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
    ):
        """Initialize RoPE.

        Precompute the cosine and sine tables for all positions up to max_seq_len.

        Steps:
            1. Compute inverse frequencies: theta_i = 1.0 / (base ^ (2i / dim))
               for i in [0, 1, ..., dim/2 - 1]
            2. Create position indices: [0, 1, ..., max_seq_len - 1]
            3. Compute outer product: freqs[pos, i] = pos * theta_i
            4. Store cos(freqs) and sin(freqs) as buffers (not parameters)

        Use self.register_buffer() so these move to the correct device
        automatically but are not updated by the optimizer.

        Args:
            dim: Dimension of the embedding (must be even).
            max_seq_len: Maximum sequence length to precompute for.
            base: Base for the geometric progression of frequencies.
        """
        super().__init__()
        raise NotImplementedError()

    def forward(
        self,
        x: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return precomputed cos and sin for the given sequence length.

        Args:
            x: Input tensor (used only to determine device/dtype).
            seq_len: Actual sequence length to return embeddings for.

        Returns:
            Tuple of (cos, sin), each of shape (seq_len, dim // 2).
        """
        raise NotImplementedError()


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to query and key tensors.

    For each pair of dimensions (x0, x1) at position m:
        rotated_x0 = x0 * cos(m * theta) - x1 * sin(m * theta)
        rotated_x1 = x0 * sin(m * theta) + x1 * cos(m * theta)

    Implementation approach:
        1. Reshape q and k to separate pairs: (..., dim) -> (..., dim//2, 2)
        2. Split each pair into (x_even, x_odd) components
        3. Apply rotation:
            q_rotated_even = q_even * cos - q_odd * sin
            q_rotated_odd  = q_even * sin + q_odd * cos
        4. Interleave back: (..., dim//2, 2) -> (..., dim)
        5. Do the same for k

    Alternatively, you can work with even/odd indexed slices directly:
        q[..., 0::2] and q[..., 1::2]

    The cos and sin tensors need to be broadcast to match q/k shape.
    They come in as (seq_len, dim//2) and need to align with the
    sequence and dimension axes of q/k.

    Args:
        q: Query tensor. Shape: (batch, num_heads, seq_len, head_dim)
        k: Key tensor.   Shape: (batch, num_heads, seq_len, head_dim)
        cos: Cosine values. Shape: (seq_len, head_dim // 2)
        sin: Sine values.   Shape: (seq_len, head_dim // 2)

    Returns:
        Tuple of (q_rotated, k_rotated), same shapes as inputs.
    """
    raise NotImplementedError()
