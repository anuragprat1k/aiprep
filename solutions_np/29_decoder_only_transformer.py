"""
Solution 29 (NumPy): Decoder-Only Transformer

Pure-NumPy port of the GPT/LLaMA-style decoder-only transformer.

Forward-only (no autograd). Key numpy idioms reused from the attention drill:
    split heads:  x.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
    merge heads:  x.transpose(0, 2, 1, 3).reshape(B, S, H*dk)
    causal mask:  np.tril(np.ones((S, S)))
    stable softmax via np_nn.softmax

np_nn.Module registers every np.ndarray attribute as a trainable parameter,
so RoPE cos/sin tables and the causal mask (which must NOT count as params)
are stashed via object.__setattr__ to bypass that tracking. The token
embedding IS a parameter; the LM head is weight-tied (logits = x @ emb.T,
no separate parameter).
"""

import math
from typing import Optional

import numpy as np

from exercises.np_nn import Linear, Module, softmax


def _precompute_rope_frequencies(
    d_head: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    freqs = 1.0 / (theta ** (np.arange(0, d_head, 2).astype(np.float64) / d_head))
    positions = np.arange(max_seq_len).astype(np.float64)
    angles = np.outer(positions, freqs)  # (seq_len, d_head/2)
    cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1)  # (S, d_head)
    sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1)  # (S, d_head)
    return cos, sin


def _apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    d_half = x.shape[-1] // 2
    x_rotated = np.concatenate([-x[..., d_half:], x[..., :d_half]], axis=-1)
    seq_len = x.shape[2]
    c = cos[:seq_len][None, None, :, :]  # (1, 1, seq, d_head)
    s = sin[:seq_len][None, None, :, :]
    return x * c + x_rotated * s


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """RMSNorm: x / sqrt(mean(x**2) + eps) * weight (over last axis)."""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return x / rms * weight


class RMSNorm(Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = np.ones(d_model)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return rms_norm(x, self.weight, self.eps)


def _split_heads(x: np.ndarray, num_heads: int, d_head: int) -> np.ndarray:
    B, S, _ = x.shape
    return x.reshape(B, S, num_heads, d_head).transpose(0, 2, 1, 3)


def _merge_heads(x: np.ndarray) -> np.ndarray:
    B, H, S, d_head = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, S, H * d_head)


class CausalSelfAttention(Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 2048):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.W_q = Linear(d_model, d_model, bias=False)
        self.W_k = Linear(d_model, d_model, bias=False)
        self.W_v = Linear(d_model, d_model, bias=False)
        self.W_o = Linear(d_model, d_model, bias=False)

        cos, sin = _precompute_rope_frequencies(self.d_head, max_seq_len)
        mask = np.tril(np.ones((max_seq_len, max_seq_len)))
        mask = mask.reshape(1, 1, max_seq_len, max_seq_len)
        # Buffers, NOT parameters: bypass Module.__setattr__ ndarray tracking.
        object.__setattr__(self, "cos", cos)
        object.__setattr__(self, "sin", sin)
        object.__setattr__(self, "mask", mask)

    def forward(self, x: np.ndarray) -> np.ndarray:
        B, S, D = x.shape
        q = _split_heads(self.W_q(x), self.num_heads, self.d_head)
        k = _split_heads(self.W_k(x), self.num_heads, self.d_head)
        v = _split_heads(self.W_v(x), self.num_heads, self.d_head)

        q = _apply_rope(q, self.cos, self.sin)
        k = _apply_rope(k, self.cos, self.sin)

        scores = (q @ np.swapaxes(k, -2, -1)) / math.sqrt(self.d_head)
        causal = self.mask[:, :, :S, :S]
        scores = np.where(causal == 0, -np.inf, scores)
        attn = softmax(scores, axis=-1)
        out = _merge_heads(attn @ v)
        return self.W_o(out)


class SwiGLUFeedForward(Module):
    def __init__(self, d_model: int, d_ff: Optional[int] = None):
        super().__init__()
        if d_ff is None:
            d_ff = int(8 / 3 * d_model)
            d_ff = ((d_ff + 63) // 64) * 64
        self.W_gate = Linear(d_model, d_ff, bias=False)
        self.W_up = Linear(d_model, d_ff, bias=False)
        self.W_down = Linear(d_ff, d_model, bias=False)

    def forward(self, x: np.ndarray) -> np.ndarray:
        g = self.W_gate(x)
        silu = g * (1.0 / (1.0 + np.exp(-g)))  # SiLU = x * sigmoid(x)
        return self.W_down(silu * self.W_up(x))


class TransformerBlock(Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: Optional[int] = None,
                 max_seq_len: int = 2048):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, max_seq_len)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLUFeedForward(d_model, d_ff)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class _ModuleList(Module):
    """Minimal nn.ModuleList analogue: registers each block as a submodule
    so .modules()/.parameters() recurse, while supporting len()/iteration."""

    def __init__(self, mods):
        super().__init__()
        self._list = list(mods)
        for i, m in enumerate(self._list):
            setattr(self, f"block_{i}", m)

    def __len__(self):
        return len(self._list)

    def __iter__(self):
        return iter(self._list)

    def __getitem__(self, i):
        return self._list[i]


class DecoderOnlyTransformer(Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: Optional[int] = None,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        # Token embedding parameter, indexed by integer token ids.
        self.embedding = np.random.randn(vocab_size, d_model) / math.sqrt(d_model)
        self.layers = _ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, max_seq_len)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model)
        # LM head is weight-tied with the embedding (no separate parameter):
        # logits = x @ embedding.T computed in forward().

    @property
    def lm_head_weight(self) -> np.ndarray:
        """Tied LM head weight == the token embedding matrix."""
        return self.embedding

    def forward(self, input_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(input_ids).astype(np.int64)
        x = self.embedding[ids]  # (B, S, d_model)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x @ self.embedding.T  # weight-tied LM head -> (B, S, vocab)
