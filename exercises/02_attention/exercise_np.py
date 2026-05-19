"""
Exercise 02 (NumPy): Multi-Head Attention
=========================================

Pure-NumPy port of the attention exercise — the single highest-leverage
drill for the Scale AI loop (MHA forward from memory → GQA → MLA).

No torch, no autograd. Use the tiny `np_nn` framework for Linear/Module so
structural tests (param counts, .modules()) still apply.

    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Reshape cheat-sheet (the thing people fumble under pressure):
    torch:  x.view(B, S, H, dk).transpose(1, 2)
    numpy:  x.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
    merge:  x.transpose(0, 2, 1, 3).reshape(B, S, H*dk)

Dependencies: numpy, exercises.np_nn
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
    """Compute scaled dot-product attention.

    Steps:
        1. scores = Q @ K^T / sqrt(d_k)
        2. if mask is not None: set scores to -1e9 where mask == 0
           (convention: 1/True = KEEP, 0/False = MASK OUT)
        3. weights = softmax(scores, axis=-1)   (use np_nn.softmax — stable)
        4. if dropout is not None: weights = dropout(weights)
        5. output = weights @ V

    Args:
        query: (..., seq_len_q, d_k)
        key:   (..., seq_len_k, d_k)
        value: (..., seq_len_k, d_v)
        mask:  broadcastable to (..., seq_len_q, seq_len_k); 1=keep, 0=mask
        dropout: optional np_nn.Dropout applied to the weights

    Returns:
        output:  (..., seq_len_q, d_v)
        weights: (..., seq_len_q, seq_len_k)
    """
    raise NotImplementedError("Implement scaled_dot_product_attention")


class MultiHeadAttention(Module):
    """Multi-Head Attention.

    __init__: assert d_model % num_heads == 0; create W_q, W_k, W_v, W_o as
    Linear(d_model, d_model); optional Dropout if dropout > 0.

    forward(query, key, value, mask=None):
        1. project Q, K, V
        2. reshape (B, S, d_model) -> (B, num_heads, S, d_k)
        3. scaled_dot_product_attention
        4. merge heads -> (B, S, d_model)
        5. apply W_o
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        raise NotImplementedError("Implement MultiHeadAttention.__init__")

    def forward(self, query, key, value, mask: Optional[np.ndarray] = None):
        raise NotImplementedError("Implement MultiHeadAttention.forward")


class GroupedQueryAttention(Module):
    """Grouped-Query Attention (GQA). Fewer KV heads than query heads.

    W_q: Linear(d_model, num_heads * d_k)
    W_k, W_v: Linear(d_model, num_kv_heads * d_k)   # smaller
    W_o: Linear(d_model, d_model)

    forward: split Q into num_heads, K/V into num_kv_heads, then expand K/V
    along the head axis by np.repeat(..., num_heads // num_kv_heads, axis=1)
    so they match num_heads before attention.

    Asserts: d_model % num_heads == 0 and num_heads % num_kv_heads == 0.
    """

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        raise NotImplementedError("Implement GroupedQueryAttention.__init__")

    def forward(self, query, key, value, mask: Optional[np.ndarray] = None):
        raise NotImplementedError("Implement GroupedQueryAttention.forward")


class MultiHeadLatentAttention(Module):
    """Multi-Head Latent Attention (MLA, DeepSeek-V2).

    W_q: Linear(d_model, d_model)
    W_down_kv: Linear(d_model, d_compress)   # the cached latent
    W_up_k, W_up_v: Linear(d_compress, d_model)
    W_o: Linear(d_model, d_model)

    forward: Q = W_q(query); c = W_down_kv(key); K = W_up_k(c); V = W_up_v(c);
    split into heads; attention; merge; W_o.
    """

    def __init__(self, d_model: int, num_heads: int, d_compress: int, dropout: float = 0.0):
        super().__init__()
        raise NotImplementedError("Implement MultiHeadLatentAttention.__init__")

    def forward(self, query, key, value, mask: Optional[np.ndarray] = None):
        raise NotImplementedError("Implement MultiHeadLatentAttention.forward")
