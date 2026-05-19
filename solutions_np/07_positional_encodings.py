"""
Solution 07 (NumPy): Positional Encodings

Pure-NumPy port. Conventions matched to the torch source:
    - Sinusoidal: pe[:, 0::2] = sin, pe[:, 1::2] = cos
    - RoPE: EVEN/ODD interleave, pair i = (x[2i], x[2i+1])
    - cos/sin tables shape (seq_len, dim // 2); RoPE buffers are NOT params
"""

import math

import numpy as np

from exercises.np_nn import Module


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> np.ndarray:
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""
    pe = np.zeros((max_len, d_model))

    position = np.arange(0, max_len, dtype=np.float64)[:, None]  # (max_len, 1)
    # div_term = exp(-2i/d_model * log(10000)) = 1 / 10000^(2i/d_model)
    div_term = np.exp(
        np.arange(0, d_model, 2, dtype=np.float64) * (-math.log(10000.0) / d_model)
    )  # (d_model // 2,)

    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)

    return pe


class RotaryPositionalEmbedding(Module):
    """Rotary Positional Embedding (RoPE)."""

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
    ):
        super().__init__()
        # theta_i = 1 / (base ^ (2i / dim))   -> (dim // 2,)
        inv_freq = 1.0 / (
            base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
        )
        positions = np.arange(0, max_seq_len, dtype=np.float64)  # (max_seq_len,)
        freqs = np.outer(positions, inv_freq)  # (max_seq_len, dim // 2)

        # Buffers, NOT parameters: np_nn auto-registers np.ndarray attributes
        # as parameters, so bypass __setattr__ with object.__setattr__.
        object.__setattr__(self, "inv_freq", inv_freq)
        object.__setattr__(self, "cos_cached", np.cos(freqs))
        object.__setattr__(self, "sin_cached", np.sin(freqs))

    def forward(
        self,
        x: np.ndarray,
        seq_len: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return precomputed cos and sin for the given sequence length."""
        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )


def apply_rotary_pos_emb(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply rotary positional embeddings to query and key arrays."""
    # (seq_len, dim//2) -> (1, 1, seq_len, dim//2) for broadcast against
    # (batch, num_heads, seq_len, dim).
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    def _rotate(x: np.ndarray) -> np.ndarray:
        x_even = x[..., 0::2]  # (..., dim//2)
        x_odd = x[..., 1::2]   # (..., dim//2)

        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd = x_even * sin + x_odd * cos

        # Interleave back: stack on a new last axis then flatten last two.
        x_out = np.stack((x_rot_even, x_rot_odd), axis=-1)
        return x_out.reshape(*x_out.shape[:-2], -1)

    return _rotate(q), _rotate(k)
