"""
Exercise 09: KV Cache
=====================

Implement a key-value cache for efficient autoregressive generation.

WHY KV Cache matters:
    During autoregressive generation, the model generates one token at a time.
    Without a cache, at step t, the model must recompute attention over ALL t
    previous tokens — this means the computation grows as O(t^2) over the
    full generation. With a KV cache, we store the key and value projections
    from all previous steps. At each new step, we only compute Q, K, V for
    the NEW token, append K and V to the cache, and compute attention of the
    new query against ALL cached keys and values. This reduces per-step
    computation from O(t * d) to O(d) for the projection (though attention
    itself is still O(t) per new token).

    In practice, KV caching makes generation 10-100x faster for long sequences.

Key implementation details:
    - Pre-allocate cache tensors to avoid dynamic memory allocation
    - Track the current sequence position to know where to write
    - Support multiple layers (each transformer layer has its own KV cache)
    - During prefill (processing the prompt), fill the cache for all tokens
    - During generation, only process one new token per step

Dependencies: torch
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class KVCache:
    """Key-Value cache for efficient autoregressive generation.

    Pre-allocates tensors for keys and values across all layers.
    During generation, new keys/values are written into the cache
    at the current position, and the full cached K/V (up to that
    position) is returned for attention computation.

    The cache stores tensors of shape:
        (num_layers, batch_size, num_heads, max_seq_len, head_dim)

    Attributes:
        k_cache: Pre-allocated key cache tensor.
        v_cache: Pre-allocated value cache tensor.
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

        Pre-allocate zero tensors for keys and values with shape:
            (num_layers, max_batch_size, num_heads, max_seq_len, head_dim)

        Args:
            max_batch_size: Maximum batch size to support.
            max_seq_len: Maximum sequence length to cache.
            num_heads: Number of attention heads.
            head_dim: Dimension per attention head.
            num_layers: Number of transformer layers.
        """
        raise NotImplementedError()

    def update(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key/value and return full cached tensors.

        Write the new key and value into the cache at the given position,
        then return the full key and value tensors from position 0 up to
        (start_pos + new_seq_len).

        This is called during both:
            - Prefill: key/value have seq_len > 1 (processing prompt)
            - Generation: key/value have seq_len = 1 (one new token)

        Steps:
            1. Determine seq_len from the key tensor
            2. Write key into k_cache[layer_idx, :, :, start_pos:start_pos+seq_len, :]
            3. Write value into v_cache similarly
            4. Return cached keys and values from 0 to start_pos + seq_len

        Args:
            key: New keys to cache. Shape: (batch, num_heads, seq_len, head_dim)
            value: New values to cache. Shape: (batch, num_heads, seq_len, head_dim)
            layer_idx: Which transformer layer this belongs to.
            start_pos: Starting position to write in the cache.

        Returns:
            Tuple of (cached_keys, cached_values), each with shape:
                (batch, num_heads, start_pos + seq_len, head_dim)
        """
        raise NotImplementedError()

    def reset(self):
        """Clear the cache by zeroing out all stored keys and values."""
        raise NotImplementedError()


class CachedAttention(nn.Module):
    """Single-head or multi-head attention with optional KV caching.

    When a cache is provided:
        - Project Q, K, V from the input (which may be just the new token)
        - Update the cache with the new K, V
        - Compute attention using the new Q against ALL cached K, V
        - This is what makes autoregressive generation efficient

    When no cache is provided:
        - Standard self-attention over the full input sequence

    Architecture:
        - Separate linear projections for Q, K, V, and output
        - Scaled dot-product attention
    """

    def __init__(self, d_model: int, num_heads: int):
        """Initialize CachedAttention.

        Create linear projections for Q, K, V, and output.
        Store d_model, num_heads, and head_dim = d_model // num_heads.

        Args:
            d_model: Total model dimension.
            num_heads: Number of attention heads.
        """
        super().__init__()
        raise NotImplementedError()

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[KVCache] = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Forward pass with optional KV caching.

        Steps:
            1. Project input to Q, K, V using linear layers
            2. Reshape from (batch, seq_len, d_model) to
               (batch, num_heads, seq_len, head_dim)
            3. If cache is provided:
               a. Update cache with new K, V via cache.update()
               b. Use the returned full K, V (includes all previous tokens)
            4. Compute scaled dot-product attention:
               a. scores = Q @ K^T / sqrt(head_dim)
               b. For NON-cached mode with seq_len > 1: apply causal mask
                  (prevent attending to future positions)
               c. weights = softmax(scores)
               d. output = weights @ V
            5. Reshape back to (batch, seq_len, d_model)
            6. Apply output projection

        Note on causal masking:
            - When using cache during generation (seq_len=1), no causal mask
              is needed because we only have one query position.
            - When NOT using cache (full sequence), apply causal mask to prevent
              attending to future tokens.

        Args:
            x: Input tensor. Shape: (batch, seq_len, d_model)
               During generation with cache, seq_len=1 (just the new token).
            cache: Optional KVCache for efficient generation.
            layer_idx: Layer index for the cache.
            start_pos: Current position in the sequence (for cache).

        Returns:
            Output tensor. Shape: (batch, seq_len, d_model)
        """
        raise NotImplementedError()


def generate_with_cache(
    model_fn,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    cache: KVCache,
) -> torch.Tensor:
    """Autoregressive generation using a KV cache.

    This function demonstrates the efficiency of KV caching:
    1. Prefill: Process the entire prompt at once to fill the cache
    2. Generate: Process one token at a time, using the cache to avoid
       recomputing attention for previous tokens

    The model_fn interface:
        logits = model_fn(token_ids, cache, start_pos)
        - token_ids: (batch, seq_len) — during prefill this is the full prompt,
          during generation this is just the new token (batch, 1)
        - cache: the KVCache object
        - start_pos: int, the starting position for writing to cache
        - Returns: logits of shape (batch, seq_len, vocab_size)

    Generation loop:
        1. Prefill: logits = model_fn(input_ids, cache, start_pos=0)
        2. Get the next token from the last position's logits (greedy: argmax)
        3. Append next token to the generated sequence
        4. For each subsequent step:
           a. logits = model_fn(next_token, cache, start_pos=current_pos)
           b. next_token = argmax of logits
           c. Append to sequence

    Args:
        model_fn: Callable that takes (token_ids, cache, start_pos) -> logits.
        input_ids: Initial token IDs (prompt). Shape: (batch, prompt_len)
        max_new_tokens: Number of new tokens to generate.
        cache: KVCache to use for efficient generation.

    Returns:
        Full sequence including prompt and generated tokens.
        Shape: (batch, prompt_len + max_new_tokens)
    """
    raise NotImplementedError()
