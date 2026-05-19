"""
Exercise 07 (NumPy): Positional Encodings
=========================================

Pure-NumPy port. Implement the positional encoding schemes used in
transformer models. Without positional information, transformers are
permutation-invariant — they cannot distinguish orderings of the same tokens.

Why this matters:
- Why transformers need position information at all
- Tradeoffs between learned vs fixed encodings
- RoPE (LLaMA, Mistral, ...): encodes RELATIVE position in attention scores
  so dot(q_m, k_n) depends only on (m - n)

No torch, no autograd. RoPE is an nn.Module in the torch source, so the
NumPy port subclasses `exercises.np_nn.Module`. The cos/sin/inv_freq tables
are buffers, NOT parameters — store them with object.__setattr__ so they do
not land in the np_nn parameter registry.

CONVENTION (match exactly): the source pairs dimensions as the
EVEN/ODD interleave: pair i = (x[2i], x[2i+1]). cos/sin have shape
(seq_len, dim // 2).

Dependencies: numpy, exercises.np_nn
"""

import math

import numpy as np

from exercises.np_nn import Module


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> np.ndarray:
    """Compute sinusoidal positional encodings (Vaswani et al., 2017).

    The positional encoding for position `pos` and dimension `i` is:
        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Each position gets a unique encoding, and nearby positions get similar
    encodings (helps the model learn relative positions).

    Implementation hint (NumPy):
        1. position = np.arange(max_len)[:, None]            -> (max_len, 1)
        2. div_term = exp(arange(0, d_model, 2) * (-log(10000)/d_model))
                                                              -> (d_model//2,)
        3. angles = position * div_term                       -> (max_len, d_model//2)
        4. pe[:, 0::2] = sin(angles); pe[:, 1::2] = cos(angles)

    Args:
        max_len: Maximum sequence length.
        d_model: Model embedding dimension. Must be even.

    Returns:
        Positional encoding array of shape (max_len, d_model).
    """
    raise NotImplementedError("Implement sinusoidal_positional_encoding")


class RotaryPositionalEmbedding(Module):
    """Rotary Positional Embedding (RoPE) from Su et al., 2021.

    RoPE encodes position by rotating query and key vectors. The key insight
    is that dot(q_m, k_n) depends only on the RELATIVE position (m - n).

    How it works:
        - Pair consecutive dims: (x0, x1), (x2, x3), ...
        - For pair i at position m, rotate by angle m * theta_i
        - theta_i = 1 / (base ^ (2i / dim))   for i in [0, dim/2 - 1]

    This module precomputes cos and sin tables. The rotation itself is
    applied by apply_rotary_pos_emb().
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
    ):
        """Initialize RoPE.

        Precompute the cosine and sine tables for all positions up to
        max_seq_len.

        Steps (NumPy):
            1. inv_freq = 1.0 / (base ** (np.arange(0, dim, 2) / dim))
                                                          -> (dim // 2,)
            2. positions = np.arange(max_seq_len)         -> (max_seq_len,)
            3. freqs = np.outer(positions, inv_freq)      -> (max_seq_len, dim//2)
            4. cache np.cos(freqs) and np.sin(freqs)

        Store inv_freq / cos_cached / sin_cached as BUFFERS (not parameters).
        The np_nn registry treats any np.ndarray attribute as a parameter, so
        use object.__setattr__ to keep these out of .parameters().

        Args:
            dim: Dimension of the embedding (must be even).
            max_seq_len: Maximum sequence length to precompute for.
            base: Base for the geometric progression of frequencies.
        """
        super().__init__()
        raise NotImplementedError("Implement RotaryPositionalEmbedding.__init__")

    def forward(
        self,
        x: np.ndarray,
        seq_len: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return precomputed cos and sin for the given sequence length.

        Args:
            x: Input array (unused here; kept for API parity with torch).
            seq_len: Actual sequence length to return embeddings for.

        Returns:
            Tuple of (cos, sin), each of shape (seq_len, dim // 2).
        """
        raise NotImplementedError("Implement RotaryPositionalEmbedding.forward")


def apply_rotary_pos_emb(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply rotary positional embeddings to query and key arrays.

    For each pair (x0, x1) at position m:
        rotated_x0 = x0 * cos(m * theta) - x1 * sin(m * theta)
        rotated_x1 = x0 * sin(m * theta) + x1 * cos(m * theta)

    Implementation approach (EVEN/ODD interleave — match the source):
        1. x_even = x[..., 0::2]   x_odd = x[..., 1::2]   (each (..., dim//2))
        2. broadcast cos/sin (seq_len, dim//2) -> (1, 1, seq_len, dim//2)
        3. out_even = x_even * cos - x_odd * sin
           out_odd  = x_even * sin + x_odd * cos
        4. interleave back: stack on a new last axis then reshape to (..., dim)

    Args:
        q: Query array. Shape: (batch, num_heads, seq_len, head_dim)
        k: Key array.   Shape: (batch, num_heads, seq_len, head_dim)
        cos: Cosine values. Shape: (seq_len, head_dim // 2)
        sin: Sine values.   Shape: (seq_len, head_dim // 2)

    Returns:
        Tuple of (q_rotated, k_rotated), same shapes as inputs.
    """
    raise NotImplementedError("Implement apply_rotary_pos_emb")
