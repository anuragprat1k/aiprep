"""
Solution 09 (NumPy): KV Cache

Pure-NumPy port. Reshape semantics:
    torch:  x.view(B, S, H, dk).transpose(1, 2)
    numpy:  x.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
    merge:  x.transpose(0, 2, 1, 3).reshape(B, S, H*dk)
"""

import math
from typing import Optional

import numpy as np

from exercises.np_nn import Linear, Module, softmax


class KVCache:
    """Key-Value cache for efficient autoregressive generation."""

    def __init__(
        self,
        max_batch_size: int,
        max_seq_len: int,
        num_heads: int,
        head_dim: int,
        num_layers: int = 1,
    ):
        # Pre-allocate cache arrays: (num_layers, batch, heads, max_seq, head_dim)
        self.k_cache = np.zeros(
            (num_layers, max_batch_size, num_heads, max_seq_len, head_dim)
        )
        self.v_cache = np.zeros(
            (num_layers, max_batch_size, num_heads, max_seq_len, head_dim)
        )

    def update(
        self,
        key: np.ndarray,
        value: np.ndarray,
        layer_idx: int,
        start_pos: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update cache and return full K, V up to current position."""
        seq_len = key.shape[2]

        # Write new K, V into the cache.
        self.k_cache[layer_idx, :, :, start_pos:start_pos + seq_len, :] = key
        self.v_cache[layer_idx, :, :, start_pos:start_pos + seq_len, :] = value

        # Return full cached K, V from 0 to current end position.
        end_pos = start_pos + seq_len
        cached_k = self.k_cache[layer_idx, :, :, :end_pos, :]
        cached_v = self.v_cache[layer_idx, :, :, :end_pos, :]

        return cached_k, cached_v

    def reset(self):
        """Clear the cache."""
        self.k_cache[...] = 0.0
        self.v_cache[...] = 0.0


def _split_heads(x: np.ndarray, num_heads: int, head_dim: int) -> np.ndarray:
    B, S, _ = x.shape
    return x.reshape(B, S, num_heads, head_dim).transpose(0, 2, 1, 3)


def _merge_heads(x: np.ndarray) -> np.ndarray:
    B, H, S, dk = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, S, H * dk)


class CachedAttention(Module):
    """Multi-head attention with optional KV caching."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.W_q = Linear(d_model, d_model)
        self.W_k = Linear(d_model, d_model)
        self.W_v = Linear(d_model, d_model)
        self.W_o = Linear(d_model, d_model)

    def forward(
        self,
        x: np.ndarray,
        cache: Optional[KVCache] = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> np.ndarray:
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V then split into heads.
        Q = _split_heads(self.W_q(x), self.num_heads, self.head_dim)
        K = _split_heads(self.W_k(x), self.num_heads, self.head_dim)
        V = _split_heads(self.W_v(x), self.num_heads, self.head_dim)

        # Update cache if provided (returns the full cached K, V).
        if cache is not None:
            K, V = cache.update(K, V, layer_idx, start_pos)

        # Scaled dot-product attention.
        # Q: (batch, heads, seq_q, head_dim); K: (batch, heads, seq_kv, head_dim)
        scores = Q @ np.swapaxes(K, -2, -1) / math.sqrt(self.head_dim)

        # Apply causal mask only when NOT using cache (full sequence).
        if cache is None and seq_len > 1:
            causal_mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
            scores = np.where(causal_mask[None, None, :, :], -1e9, scores)

        weights = softmax(scores, axis=-1)
        output = weights @ V

        # Merge heads: (batch, heads, seq, head_dim) -> (batch, seq, d_model).
        output = _merge_heads(output)

        # Output projection.
        return self.W_o(output)


def generate_with_cache(
    model_fn,
    input_ids: np.ndarray,
    max_new_tokens: int,
    cache: KVCache,
) -> np.ndarray:
    """Autoregressive generation using a KV cache."""
    # Prefill: process the full prompt.
    logits = model_fn(input_ids, cache, 0)

    # Greedy next token from the last position -> (batch, 1).
    next_token = np.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    generated = [input_ids, next_token]

    current_pos = input_ids.shape[1]

    # Generate the remaining tokens one at a time.
    for _ in range(max_new_tokens - 1):
        logits = model_fn(next_token, cache, current_pos)
        next_token = np.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        generated.append(next_token)
        current_pos += 1

    return np.concatenate(generated, axis=1)
