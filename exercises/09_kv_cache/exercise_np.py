"""
Exercise 09 (NumPy): KV Cache
=============================

Pure-NumPy port of the KV-cache exercise — implement a key-value cache for
efficient autoregressive generation.

WHY KV Cache matters:
    During autoregressive generation, the model generates one token at a time.
    Without a cache, at step t, the model must recompute attention over ALL t
    previous tokens — O(t^2) over the full generation. With a KV cache, we
    store the key and value projections from all previous steps. At each new
    step, we only compute Q, K, V for the NEW token, append K and V to the
    cache, and compute attention of the new query against ALL cached keys and
    values.

No torch, no autograd. Use the tiny `np_nn` framework for Linear/Module so
structural tests (param counts, .modules()) still apply.

Reshape cheat-sheet (the thing people fumble under pressure):
    torch:  x.view(B, S, H, dk).transpose(1, 2)
    numpy:  x.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
    merge:  x.transpose(0, 2, 1, 3).reshape(B, S, H*dk)

Dependencies: numpy, exercises.np_nn
"""

import math
from typing import Optional

import numpy as np

from exercises.np_nn import Linear, Module, softmax


class KVCache:
    """Key-Value cache for efficient autoregressive generation.

    Pre-allocates arrays for keys and values across all layers. During
    generation, new keys/values are written into the cache at the current
    position, and the full cached K/V (up to that position) is returned for
    attention computation.

    The cache stores arrays of shape:
        (num_layers, batch_size, num_heads, max_seq_len, head_dim)

    Attributes:
        k_cache: Pre-allocated key cache array (np.zeros).
        v_cache: Pre-allocated value cache array (np.zeros).
    """

    def __init__(
        self,
        max_batch_size: int,
        max_seq_len: int,
        num_heads: int,
        head_dim: int,
        num_layers: int = 1,
    ):
        """Initialize the KV cache.

        Pre-allocate zero arrays for keys and values with shape:
            (num_layers, max_batch_size, num_heads, max_seq_len, head_dim)

        Args:
            max_batch_size: Maximum batch size to support.
            max_seq_len: Maximum sequence length to cache.
            num_heads: Number of attention heads.
            head_dim: Dimension per attention head.
            num_layers: Number of transformer layers.
        """
        raise NotImplementedError("Implement KVCache.__init__")

    def update(
        self,
        key: np.ndarray,
        value: np.ndarray,
        layer_idx: int,
        start_pos: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update the cache with new key/value and return full cached arrays.

        Write the new key and value into the cache at the given position,
        then return the full key and value arrays from position 0 up to
        (start_pos + new_seq_len).

        This is called during both:
            - Prefill: key/value have seq_len > 1 (processing prompt)
            - Generation: key/value have seq_len = 1 (one new token)

        Steps:
            1. Determine seq_len from the key array (key.shape[2])
            2. Write key into k_cache[layer_idx, :, :, start_pos:start_pos+seq_len, :]
            3. Write value into v_cache similarly
            4. Return cached keys and values from 0 to start_pos + seq_len

        Args:
            key: New keys. Shape: (batch, num_heads, seq_len, head_dim)
            value: New values. Shape: (batch, num_heads, seq_len, head_dim)
            layer_idx: Which transformer layer this belongs to.
            start_pos: Starting position to write in the cache.

        Returns:
            Tuple of (cached_keys, cached_values), each with shape:
                (batch, num_heads, start_pos + seq_len, head_dim)
        """
        raise NotImplementedError("Implement KVCache.update")

    def reset(self):
        """Clear the cache by zeroing out all stored keys and values."""
        raise NotImplementedError("Implement KVCache.reset")


class CachedAttention(Module):
    """Multi-head attention with optional KV caching.

    When a cache is provided:
        - Project Q, K, V from the input (which may be just the new token)
        - Update the cache with the new K, V
        - Compute attention using the new Q against ALL cached K, V

    When no cache is provided:
        - Standard self-attention over the full input sequence, with a causal
          mask when seq_len > 1.

    Architecture:
        - Separate Linear projections for Q, K, V, and output
        - Scaled dot-product attention
    """

    def __init__(self, d_model: int, num_heads: int):
        """Initialize CachedAttention.

        assert d_model % num_heads == 0; store d_model, num_heads, and
        head_dim = d_model // num_heads; create W_q, W_k, W_v, W_o as
        Linear(d_model, d_model).

        Args:
            d_model: Total model dimension.
            num_heads: Number of attention heads.
        """
        super().__init__()
        raise NotImplementedError("Implement CachedAttention.__init__")

    def forward(
        self,
        x: np.ndarray,
        cache: Optional[KVCache] = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> np.ndarray:
        """Forward pass with optional KV caching.

        Steps:
            1. Project input to Q, K, V using the Linear layers
            2. Reshape (B, S, d_model) -> (B, num_heads, S, head_dim) via
               reshape(B, S, H, dk).transpose(0, 2, 1, 3)
            3. If cache is provided: K, V = cache.update(K, V, layer_idx, start_pos)
               (now K, V include all previous tokens)
            4. Scaled dot-product attention:
               a. scores = Q @ K^T / sqrt(head_dim)
               b. For NON-cached mode with seq_len > 1: apply causal mask
                  (np.triu(ones, k=1) positions set to -1e9 / -inf)
               c. weights = softmax(scores, axis=-1)
               d. output = weights @ V
            5. Merge heads back to (B, S, d_model) via
               transpose(0, 2, 1, 3).reshape(B, S, d_model)
            6. Apply output projection W_o

        Note on causal masking:
            - With cache during generation (seq_len=1) no causal mask is needed
              (only one query position).
            - Without cache (full sequence) apply the causal mask.

        Args:
            x: Input. Shape: (batch, seq_len, d_model). During cached
               generation seq_len=1 (just the new token).
            cache: Optional KVCache for efficient generation.
            layer_idx: Layer index for the cache.
            start_pos: Current position in the sequence (for cache).

        Returns:
            Output. Shape: (batch, seq_len, d_model)
        """
        raise NotImplementedError("Implement CachedAttention.forward")


def generate_with_cache(
    model_fn,
    input_ids: np.ndarray,
    max_new_tokens: int,
    cache: KVCache,
) -> np.ndarray:
    """Autoregressive generation using a KV cache.

    1. Prefill: process the entire prompt at once to fill the cache
    2. Generate: process one token at a time, using the cache to avoid
       recomputing attention for previous tokens

    The model_fn interface:
        logits = model_fn(token_ids, cache, start_pos)
        - token_ids: (batch, seq_len) — full prompt during prefill, just the
          new token (batch, 1) during generation
        - cache: the KVCache object
        - start_pos: int, starting position for writing to cache
        - Returns: logits of shape (batch, seq_len, vocab_size)

    Generation loop:
        1. Prefill: logits = model_fn(input_ids, cache, start_pos=0)
        2. next_token = argmax of logits at the last position (greedy),
           shape (batch, 1)
        3. Append next token to the generated sequence
        4. For each subsequent step:
           a. logits = model_fn(next_token, cache, start_pos=current_pos)
           b. next_token = argmax of logits[:, -1, :]
           c. Append to sequence

    Args:
        model_fn: Callable (token_ids, cache, start_pos) -> logits.
        input_ids: Initial token IDs (prompt). Shape: (batch, prompt_len)
        max_new_tokens: Number of new tokens to generate.
        cache: KVCache to use for efficient generation.

    Returns:
        Full sequence including prompt and generated tokens.
        Shape: (batch, prompt_len + max_new_tokens)
    """
    raise NotImplementedError("Implement generate_with_cache")
