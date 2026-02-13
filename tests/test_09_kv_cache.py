"""
Tests for Exercise 09: KV Cache

Tests verify that the KV cache produces the same outputs as full recomputation,
that the cache grows correctly, and that cached generation matches naive generation.
"""

import pytest
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("09_kv_cache")
KVCache = _mod.KVCache
CachedAttention = _mod.CachedAttention
generate_with_cache = _mod.generate_with_cache


# ============================================================================
# KVCache Tests
# ============================================================================


class TestKVCache:
    """Tests for the KVCache class."""

    def test_initialization_shape(self):
        """Cache tensors should have the correct pre-allocated shape."""
        cache = KVCache(
            max_batch_size=2, max_seq_len=32, num_heads=4,
            head_dim=16, num_layers=3,
        )
        assert cache.k_cache.shape == (3, 2, 4, 32, 16)
        assert cache.v_cache.shape == (3, 2, 4, 32, 16)

    def test_initialization_zeros(self):
        """Cache should be initialized to zeros."""
        cache = KVCache(
            max_batch_size=2, max_seq_len=16, num_heads=2,
            head_dim=8, num_layers=1,
        )
        assert torch.all(cache.k_cache == 0)
        assert torch.all(cache.v_cache == 0)

    def test_update_returns_correct_shape(self):
        """update() should return K, V with shape up to current position."""
        cache = KVCache(
            max_batch_size=2, max_seq_len=32, num_heads=4,
            head_dim=16, num_layers=1,
        )
        key = torch.randn(2, 4, 5, 16)  # seq_len=5
        value = torch.randn(2, 4, 5, 16)

        cached_k, cached_v = cache.update(key, value, layer_idx=0, start_pos=0)

        assert cached_k.shape == (2, 4, 5, 16)
        assert cached_v.shape == (2, 4, 5, 16)

    def test_update_grows_correctly(self):
        """Cache should grow as more tokens are added."""
        cache = KVCache(
            max_batch_size=1, max_seq_len=32, num_heads=2,
            head_dim=8, num_layers=1,
        )

        # First update: 5 tokens
        k1 = torch.randn(1, 2, 5, 8)
        v1 = torch.randn(1, 2, 5, 8)
        cached_k, cached_v = cache.update(k1, v1, layer_idx=0, start_pos=0)
        assert cached_k.shape == (1, 2, 5, 8)

        # Second update: 1 more token
        k2 = torch.randn(1, 2, 1, 8)
        v2 = torch.randn(1, 2, 1, 8)
        cached_k, cached_v = cache.update(k2, v2, layer_idx=0, start_pos=5)
        assert cached_k.shape == (1, 2, 6, 8)

        # Third update: 1 more token
        k3 = torch.randn(1, 2, 1, 8)
        v3 = torch.randn(1, 2, 1, 8)
        cached_k, cached_v = cache.update(k3, v3, layer_idx=0, start_pos=6)
        assert cached_k.shape == (1, 2, 7, 8)

    def test_update_preserves_previous_data(self, tolerance):
        """Previous cache entries should not be overwritten by new updates."""
        cache = KVCache(
            max_batch_size=1, max_seq_len=32, num_heads=2,
            head_dim=8, num_layers=1,
        )

        # First update
        k1 = torch.randn(1, 2, 3, 8)
        v1 = torch.randn(1, 2, 3, 8)
        cache.update(k1, v1, layer_idx=0, start_pos=0)

        # Second update
        k2 = torch.randn(1, 2, 2, 8)
        v2 = torch.randn(1, 2, 2, 8)
        cached_k, cached_v = cache.update(k2, v2, layer_idx=0, start_pos=3)

        # First 3 positions should still contain k1
        assert torch.allclose(cached_k[:, :, :3, :], k1, **tolerance)
        # Positions 3-4 should contain k2
        assert torch.allclose(cached_k[:, :, 3:5, :], k2, **tolerance)

    def test_multi_layer_independence(self):
        """Different layers should have independent caches."""
        cache = KVCache(
            max_batch_size=1, max_seq_len=16, num_heads=2,
            head_dim=8, num_layers=3,
        )

        k0 = torch.randn(1, 2, 4, 8)
        v0 = torch.randn(1, 2, 4, 8)
        cache.update(k0, v0, layer_idx=0, start_pos=0)

        k1 = torch.randn(1, 2, 4, 8)
        v1 = torch.randn(1, 2, 4, 8)
        cache.update(k1, v1, layer_idx=1, start_pos=0)

        # Layer 0 and layer 1 should have different data
        assert not torch.allclose(
            cache.k_cache[0, :, :, :4, :],
            cache.k_cache[1, :, :, :4, :],
        )

    def test_reset_clears_cache(self):
        """reset() should zero out all cached data."""
        cache = KVCache(
            max_batch_size=1, max_seq_len=16, num_heads=2,
            head_dim=8, num_layers=1,
        )

        k = torch.randn(1, 2, 5, 8)
        v = torch.randn(1, 2, 5, 8)
        cache.update(k, v, layer_idx=0, start_pos=0)

        cache.reset()

        assert torch.all(cache.k_cache == 0)
        assert torch.all(cache.v_cache == 0)


# ============================================================================
# CachedAttention Tests
# ============================================================================


class TestCachedAttention:
    """Tests for CachedAttention module."""

    def test_output_shape_no_cache(self):
        """Output shape should match input shape without cache."""
        attn = CachedAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 10, 64)
        output = attn(x)
        assert output.shape == (2, 10, 64)

    def test_output_shape_with_cache(self):
        """Output shape should be (batch, 1, d_model) when generating one token."""
        d_model, num_heads = 64, 4
        head_dim = d_model // num_heads
        attn = CachedAttention(d_model=d_model, num_heads=num_heads)
        cache = KVCache(
            max_batch_size=2, max_seq_len=32, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        # Prefill with 5 tokens
        x_prefill = torch.randn(2, 5, d_model)
        output = attn(x_prefill, cache=cache, layer_idx=0, start_pos=0)
        assert output.shape == (2, 5, d_model)

        # Generate 1 new token
        x_new = torch.randn(2, 1, d_model)
        output = attn(x_new, cache=cache, layer_idx=0, start_pos=5)
        assert output.shape == (2, 1, d_model)

    def test_cached_matches_full_recomputation(self, tolerance):
        """Cached attention should produce same output as full recomputation.

        This is THE key correctness test. We process tokens one by one with
        cache and compare to processing all tokens at once without cache.
        """
        d_model, num_heads = 64, 4
        head_dim = d_model // num_heads
        seq_len = 6

        attn = CachedAttention(d_model=d_model, num_heads=num_heads)
        attn.eval()

        # Build input sequence
        x = torch.randn(1, seq_len, d_model)

        # Method 1: Full recomputation (no cache)
        full_output = attn(x)

        # Method 2: Incremental with cache
        cache = KVCache(
            max_batch_size=1, max_seq_len=32, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        incremental_outputs = []
        for t in range(seq_len):
            token = x[:, t:t+1, :]  # (1, 1, d_model)
            out = attn(token, cache=cache, layer_idx=0, start_pos=t)
            incremental_outputs.append(out)

        cached_output = torch.cat(incremental_outputs, dim=1)

        # The output for each position should match
        assert torch.allclose(full_output, cached_output, atol=1e-4, rtol=1e-3), (
            f"Max difference: {(full_output - cached_output).abs().max().item()}"
        )

    def test_has_linear_layers(self):
        """CachedAttention should have projection layers."""
        attn = CachedAttention(d_model=64, num_heads=4)
        linear_layers = [m for m in attn.modules() if isinstance(m, nn.Linear)]
        assert len(linear_layers) >= 4

    def test_gradients_flow(self):
        """Gradients should flow through CachedAttention."""
        attn = CachedAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 5, 64, requires_grad=True)
        output = attn(x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None

    def test_deterministic_eval(self):
        """Same input should produce same output in eval mode."""
        attn = CachedAttention(d_model=64, num_heads=4)
        attn.eval()
        x = torch.randn(1, 5, 64)
        out1 = attn(x)
        out2 = attn(x)
        assert torch.allclose(out1, out2)


# ============================================================================
# generate_with_cache Tests
# ============================================================================


class TestGenerateWithCache:
    """Tests for autoregressive generation with KV cache."""

    def _make_simple_model(self, d_model=64, num_heads=4, vocab_size=50):
        """Create a simple model for testing generation."""
        head_dim = d_model // num_heads
        attn = CachedAttention(d_model=d_model, num_heads=num_heads)
        embedding = nn.Embedding(vocab_size, d_model)
        lm_head = nn.Linear(d_model, vocab_size)

        def model_fn(token_ids, cache, start_pos):
            x = embedding(token_ids)
            x = attn(x, cache=cache, layer_idx=0, start_pos=start_pos)
            return lm_head(x)

        return model_fn, attn, embedding, lm_head, head_dim

    def test_output_length(self):
        """Generated sequence should be prompt_len + max_new_tokens."""
        d_model, num_heads, vocab_size = 64, 4, 50
        model_fn, _, _, _, head_dim = self._make_simple_model(d_model, num_heads, vocab_size)

        prompt = torch.randint(0, vocab_size, (1, 5))
        max_new_tokens = 10
        cache = KVCache(
            max_batch_size=1, max_seq_len=64, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        output = generate_with_cache(model_fn, prompt, max_new_tokens, cache)

        assert output.shape == (1, 5 + max_new_tokens)

    def test_prompt_preserved(self):
        """The prompt should be preserved at the start of the output."""
        d_model, num_heads, vocab_size = 64, 4, 50
        model_fn, _, _, _, head_dim = self._make_simple_model(d_model, num_heads, vocab_size)

        prompt = torch.randint(0, vocab_size, (1, 5))
        cache = KVCache(
            max_batch_size=1, max_seq_len=64, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        output = generate_with_cache(model_fn, prompt, 10, cache)

        assert torch.equal(output[:, :5], prompt)

    def test_cached_generation_matches_naive(self):
        """Cached generation should produce same tokens as naive autoregressive generation.

        Naive generation: at each step, re-process the ENTIRE sequence.
        Cached generation: at each step, only process the new token.
        Both should produce the same token sequence.
        """
        d_model, num_heads, vocab_size = 64, 4, 50
        head_dim = d_model // num_heads

        attn = CachedAttention(d_model=d_model, num_heads=num_heads)
        embedding = nn.Embedding(vocab_size, d_model)
        lm_head = nn.Linear(d_model, vocab_size)
        attn.eval()

        # Naive generation (no cache, full recomputation each step)
        prompt = torch.randint(0, vocab_size, (1, 3))
        max_new_tokens = 8
        naive_sequence = prompt.clone()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                x = embedding(naive_sequence)
                x = attn(x)  # No cache - full recomputation
                logits = lm_head(x)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                naive_sequence = torch.cat([naive_sequence, next_token], dim=1)

        # Cached generation
        def model_fn(token_ids, cache, start_pos):
            with torch.no_grad():
                x = embedding(token_ids)
                x = attn(x, cache=cache, layer_idx=0, start_pos=start_pos)
                return lm_head(x)

        cache = KVCache(
            max_batch_size=1, max_seq_len=64, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        cached_sequence = generate_with_cache(model_fn, prompt, max_new_tokens, cache)

        assert torch.equal(naive_sequence, cached_sequence), (
            f"Naive: {naive_sequence}\nCached: {cached_sequence}"
        )

    def test_generated_tokens_valid(self):
        """Generated tokens should be valid vocabulary indices."""
        d_model, num_heads, vocab_size = 64, 4, 50
        model_fn, _, _, _, head_dim = self._make_simple_model(d_model, num_heads, vocab_size)

        prompt = torch.randint(0, vocab_size, (1, 5))
        cache = KVCache(
            max_batch_size=1, max_seq_len=64, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        output = generate_with_cache(model_fn, prompt, 10, cache)

        assert (output >= 0).all()
        assert (output < vocab_size).all()

    def test_batch_generation(self):
        """Should support batched generation."""
        d_model, num_heads, vocab_size = 64, 4, 50
        model_fn, _, _, _, head_dim = self._make_simple_model(d_model, num_heads, vocab_size)

        batch_size = 3
        prompt = torch.randint(0, vocab_size, (batch_size, 4))
        cache = KVCache(
            max_batch_size=batch_size, max_seq_len=64, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        output = generate_with_cache(model_fn, prompt, 5, cache)
        assert output.shape == (batch_size, 4 + 5)
