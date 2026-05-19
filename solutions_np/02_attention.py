"""
Solution 02 (NumPy): Multi-Head Attention

Pure-NumPy port. Reshape semantics:
    torch:  x.view(B, S, H, dk).transpose(1, 2)
    numpy:  x.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
"""

import math
from typing import Optional

import numpy as np

from exercises.np_nn import Dropout, Linear, Module, softmax


def scaled_dot_product_attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    mask: Optional[np.ndarray] = None,
    dropout: Optional[Dropout] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled dot-product attention. mask: 1/True = keep, 0/False = mask out."""
    d_k = query.shape[-1]
    scores = query @ np.swapaxes(key, -2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)
    attention_weights = softmax(scores, axis=-1)
    if dropout is not None:
        attention_weights = dropout(attention_weights)
    output = attention_weights @ value
    return output, attention_weights


def _split_heads(x: np.ndarray, num_heads: int, d_k: int) -> np.ndarray:
    B, S, _ = x.shape
    return x.reshape(B, S, num_heads, d_k).transpose(0, 2, 1, 3)


def _merge_heads(x: np.ndarray) -> np.ndarray:
    B, H, S, d_k = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, S, H * d_k)


class MultiHeadAttention(Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = Linear(d_model, d_model)
        self.W_k = Linear(d_model, d_model)
        self.W_v = Linear(d_model, d_model)
        self.W_o = Linear(d_model, d_model)
        self.dropout = Dropout(dropout) if dropout > 0.0 else None

    def forward(self, query, key, value, mask: Optional[np.ndarray] = None):
        Q = _split_heads(self.W_q(query), self.num_heads, self.d_k)
        K = _split_heads(self.W_k(key), self.num_heads, self.d_k)
        V = _split_heads(self.W_v(value), self.num_heads, self.d_k)
        out, _ = scaled_dot_product_attention(Q, K, V, mask=mask, dropout=self.dropout)
        return self.W_o(_merge_heads(out))


class GroupedQueryAttention(Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_heads
        self.num_queries_per_kv = num_heads // num_kv_heads
        self.W_q = Linear(d_model, num_heads * self.d_k)
        self.W_k = Linear(d_model, num_kv_heads * self.d_k)
        self.W_v = Linear(d_model, num_kv_heads * self.d_k)
        self.W_o = Linear(d_model, d_model)
        self.dropout = Dropout(dropout) if dropout > 0.0 else None

    def forward(self, query, key, value, mask: Optional[np.ndarray] = None):
        Q = _split_heads(self.W_q(query), self.num_heads, self.d_k)
        K = _split_heads(self.W_k(key), self.num_kv_heads, self.d_k)
        V = _split_heads(self.W_v(value), self.num_kv_heads, self.d_k)
        # Expand KV heads to match query heads (repeat each KV head's group).
        K = np.repeat(K, self.num_queries_per_kv, axis=1)
        V = np.repeat(V, self.num_queries_per_kv, axis=1)
        out, _ = scaled_dot_product_attention(Q, K, V, mask=mask, dropout=self.dropout)
        return self.W_o(_merge_heads(out))


class MultiHeadLatentAttention(Module):
    def __init__(self, d_model: int, num_heads: int, d_compress: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_compress = d_compress
        self.W_q = Linear(d_model, d_model)
        self.W_down_kv = Linear(d_model, d_compress)
        self.W_up_k = Linear(d_compress, d_model)
        self.W_up_v = Linear(d_compress, d_model)
        self.W_o = Linear(d_model, d_model)
        self.dropout = Dropout(dropout) if dropout > 0.0 else None

    def forward(self, query, key, value, mask: Optional[np.ndarray] = None):
        Q = self.W_q(query)
        c = self.W_down_kv(key)
        K = self.W_up_k(c)
        V = self.W_up_v(c)
        Q = _split_heads(Q, self.num_heads, self.d_k)
        K = _split_heads(K, self.num_heads, self.d_k)
        V = _split_heads(V, self.num_heads, self.d_k)
        out, _ = scaled_dot_product_attention(Q, K, V, mask=mask, dropout=self.dropout)
        return self.W_o(_merge_heads(out))
