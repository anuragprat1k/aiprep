"""
Solution 09: KV Cache
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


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
        # Pre-allocate cache tensors: (num_layers, batch, heads, max_seq, head_dim)
        self.k_cache = torch.zeros(num_layers, max_batch_size, num_heads, max_seq_len, head_dim)
        self.v_cache = torch.zeros(num_layers, max_batch_size, num_heads, max_seq_len, head_dim)

    def update(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update cache and return full K, V up to current position."""
        seq_len = key.shape[2]

        # Write new K, V into cache
        self.k_cache[layer_idx, :, :, start_pos:start_pos + seq_len, :] = key
        self.v_cache[layer_idx, :, :, start_pos:start_pos + seq_len, :] = value

        # Return full cached K, V from 0 to current end position
        end_pos = start_pos + seq_len
        cached_k = self.k_cache[layer_idx, :, :, :end_pos, :]
        cached_v = self.v_cache[layer_idx, :, :, :end_pos, :]

        return cached_k, cached_v

    def reset(self):
        """Clear the cache."""
        self.k_cache.zero_()
        self.v_cache.zero_()


class CachedAttention(nn.Module):
    """Multi-head attention with optional KV caching."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[KVCache] = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape to (batch, num_heads, seq_len, head_dim)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Update cache if provided
        if cache is not None:
            K, V = cache.update(K, V, layer_idx, start_pos)

        # Scaled dot-product attention
        # Q: (batch, heads, seq_q, head_dim)
        # K: (batch, heads, seq_kv, head_dim)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask when NOT using cache (full sequence processing)
        if cache is None and seq_len > 1:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device), diagonal=1
            ).bool()
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, V)

        # Reshape back: (batch, heads, seq_len, head_dim) -> (batch, seq_len, d_model)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Output projection
        return self.W_o(output)


def generate_with_cache(
    model_fn,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    cache: KVCache,
) -> torch.Tensor:
    """Autoregressive generation using a KV cache."""
    # Prefill: process the full prompt
    logits = model_fn(input_ids, cache, 0)

    # Get next token from last position
    next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (batch, 1)
    generated = [input_ids, next_token]

    current_pos = input_ids.shape[1]

    # Generate remaining tokens one at a time
    for i in range(max_new_tokens - 1):
        logits = model_fn(next_token, cache, current_pos)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token)
        current_pos += 1

    return torch.cat(generated, dim=1)
