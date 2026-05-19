"""
Tests for NumPy Exercise 09: KV Cache

Self-contained: verifies the cache grows correctly, that cached incremental
attention equals full recomputation, and that cached generation matches naive
autoregressive generation. No torch.

The original autograd-flow test is replaced with a finite-difference
input-sensitivity check (NumPy has no autograd, but a correct forward must be
input-sensitive and finite — the property the grad test really protected).
"""

import math
import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.np_nn import Linear, Module
from tests_np.conftest import _import_exercise_np

_mod = _import_exercise_np("09_kv_cache")
KVCache = _mod.KVCache
CachedAttention = _mod.CachedAttention
generate_with_cache = _mod.generate_with_cache


# ---------------------------------------------------------------------------
# Tiny pure-NumPy Embedding (np_nn has Linear/Module only). Weights drawn from
# the global RNG so the seed=42 autouse fixture keeps it deterministic.
# ---------------------------------------------------------------------------
class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.weight = np.random.randn(num_embeddings, embedding_dim)

    def forward(self, idx: np.ndarray) -> np.ndarray:
        return self.weight[idx]


def _finite_and_sensitive(fn, x):
    """Output is finite and a small input perturbation changes it (Jacobian != 0)."""
    y0 = fn(x)
    assert np.all(np.isfinite(y0))
    eps = 1e-4
    xp = x.copy()
    xp.flat[0] += eps
    y1 = fn(xp)
    assert np.all(np.isfinite(y1))
    assert not np.allclose(y0, y1), "output is insensitive to input — broken forward"


# ============================================================================
# KVCache Tests
# ============================================================================


class TestKVCache:
    """Tests for the KVCache class."""

    def test_initialization_shape(self):
        """Cache arrays should have the correct pre-allocated shape."""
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
        assert np.all(cache.k_cache == 0)
        assert np.all(cache.v_cache == 0)

    def test_update_returns_correct_shape(self):
        """update() should return K, V with shape up to current position."""
        cache = KVCache(
            max_batch_size=2, max_seq_len=32, num_heads=4,
            head_dim=16, num_layers=1,
        )
        key = np.random.randn(2, 4, 5, 16)  # seq_len=5
        value = np.random.randn(2, 4, 5, 16)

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
        k1 = np.random.randn(1, 2, 5, 8)
        v1 = np.random.randn(1, 2, 5, 8)
        cached_k, cached_v = cache.update(k1, v1, layer_idx=0, start_pos=0)
        assert cached_k.shape == (1, 2, 5, 8)

        # Second update: 1 more token
        k2 = np.random.randn(1, 2, 1, 8)
        v2 = np.random.randn(1, 2, 1, 8)
        cached_k, cached_v = cache.update(k2, v2, layer_idx=0, start_pos=5)
        assert cached_k.shape == (1, 2, 6, 8)

        # Third update: 1 more token
        k3 = np.random.randn(1, 2, 1, 8)
        v3 = np.random.randn(1, 2, 1, 8)
        cached_k, cached_v = cache.update(k3, v3, layer_idx=0, start_pos=6)
        assert cached_k.shape == (1, 2, 7, 8)

    def test_update_preserves_previous_data(self, tolerance):
        """Previous cache entries should not be overwritten by new updates."""
        cache = KVCache(
            max_batch_size=1, max_seq_len=32, num_heads=2,
            head_dim=8, num_layers=1,
        )

        # First update
        k1 = np.random.randn(1, 2, 3, 8)
        v1 = np.random.randn(1, 2, 3, 8)
        cache.update(k1, v1, layer_idx=0, start_pos=0)

        # Second update
        k2 = np.random.randn(1, 2, 2, 8)
        v2 = np.random.randn(1, 2, 2, 8)
        cached_k, cached_v = cache.update(k2, v2, layer_idx=0, start_pos=3)

        # First 3 positions should still contain k1
        assert np.allclose(cached_k[:, :, :3, :], k1, **tolerance)
        # Positions 3-4 should contain k2
        assert np.allclose(cached_k[:, :, 3:5, :], k2, **tolerance)

    def test_multi_layer_independence(self):
        """Different layers should have independent caches."""
        cache = KVCache(
            max_batch_size=1, max_seq_len=16, num_heads=2,
            head_dim=8, num_layers=3,
        )

        k0 = np.random.randn(1, 2, 4, 8)
        v0 = np.random.randn(1, 2, 4, 8)
        cache.update(k0, v0, layer_idx=0, start_pos=0)

        k1 = np.random.randn(1, 2, 4, 8)
        v1 = np.random.randn(1, 2, 4, 8)
        cache.update(k1, v1, layer_idx=1, start_pos=0)

        # Layer 0 and layer 1 should have different data
        assert not np.allclose(
            cache.k_cache[0, :, :, :4, :],
            cache.k_cache[1, :, :, :4, :],
        )

    def test_reset_clears_cache(self):
        """reset() should zero out all cached data."""
        cache = KVCache(
            max_batch_size=1, max_seq_len=16, num_heads=2,
            head_dim=8, num_layers=1,
        )

        k = np.random.randn(1, 2, 5, 8)
        v = np.random.randn(1, 2, 5, 8)
        cache.update(k, v, layer_idx=0, start_pos=0)

        cache.reset()

        assert np.all(cache.k_cache == 0)
        assert np.all(cache.v_cache == 0)


# ============================================================================
# CachedAttention Tests
# ============================================================================


class TestCachedAttention:
    """Tests for CachedAttention module."""

    def test_output_shape_no_cache(self):
        """Output shape should match input shape without cache."""
        attn = CachedAttention(d_model=64, num_heads=4)
        x = np.random.randn(2, 10, 64)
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
        x_prefill = np.random.randn(2, 5, d_model)
        output = attn(x_prefill, cache=cache, layer_idx=0, start_pos=0)
        assert output.shape == (2, 5, d_model)

        # Generate 1 new token
        x_new = np.random.randn(2, 1, d_model)
        output = attn(x_new, cache=cache, layer_idx=0, start_pos=5)
        assert output.shape == (2, 1, d_model)

    def test_cached_matches_full_recomputation(self, tolerance):
        """Cached attention should produce same output as full recomputation.

        This is THE key correctness test. We process tokens one by one with a
        cache and compare to processing all tokens at once without a cache.
        """
        d_model, num_heads = 64, 4
        head_dim = d_model // num_heads
        seq_len = 6

        attn = CachedAttention(d_model=d_model, num_heads=num_heads)
        attn.eval()

        # Build input sequence
        x = np.random.randn(1, seq_len, d_model)

        # Method 1: Full recomputation (no cache)
        full_output = attn(x)

        # Method 2: Incremental with cache
        cache = KVCache(
            max_batch_size=1, max_seq_len=32, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        incremental_outputs = []
        for t in range(seq_len):
            token = x[:, t:t + 1, :]  # (1, 1, d_model)
            out = attn(token, cache=cache, layer_idx=0, start_pos=t)
            incremental_outputs.append(out)

        cached_output = np.concatenate(incremental_outputs, axis=1)

        # The output for each position should match.
        assert np.allclose(full_output, cached_output, atol=1e-4, rtol=1e-3), (
            f"Max difference: {np.abs(full_output - cached_output).max()}"
        )

    def test_has_linear_layers(self):
        """CachedAttention should have projection layers."""
        attn = CachedAttention(d_model=64, num_heads=4)
        linear_layers = [m for m in attn.modules() if isinstance(m, Linear)]
        assert len(linear_layers) >= 4

    def test_input_sensitivity(self):
        """Replaces the torch grad-flow test: forward must be finite and
        sensitive to its input (a zero/constant forward would be broken)."""
        attn = CachedAttention(d_model=64, num_heads=4)
        x = np.random.randn(2, 5, 64)
        _finite_and_sensitive(lambda z: attn(z), x)

    def test_deterministic_eval(self):
        """Same input should produce same output in eval mode."""
        attn = CachedAttention(d_model=64, num_heads=4)
        attn.eval()
        x = np.random.randn(1, 5, 64)
        out1 = attn(x)
        out2 = attn(x)
        assert np.allclose(out1, out2)


# ============================================================================
# generate_with_cache Tests
# ============================================================================


class TestGenerateWithCache:
    """Tests for autoregressive generation with KV cache."""

    def _make_simple_model(self, d_model=64, num_heads=4, vocab_size=50):
        """Create a simple model for testing generation."""
        head_dim = d_model // num_heads
        attn = CachedAttention(d_model=d_model, num_heads=num_heads)
        embedding = Embedding(vocab_size, d_model)
        lm_head = Linear(d_model, vocab_size)

        def model_fn(token_ids, cache, start_pos):
            x = embedding(token_ids)
            x = attn(x, cache=cache, layer_idx=0, start_pos=start_pos)
            return lm_head(x)

        return model_fn, attn, embedding, lm_head, head_dim

    def test_output_length(self):
        """Generated sequence should be prompt_len + max_new_tokens."""
        d_model, num_heads, vocab_size = 64, 4, 50
        model_fn, _, _, _, head_dim = self._make_simple_model(d_model, num_heads, vocab_size)

        prompt = np.random.randint(0, vocab_size, (1, 5))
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

        prompt = np.random.randint(0, vocab_size, (1, 5))
        cache = KVCache(
            max_batch_size=1, max_seq_len=64, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        output = generate_with_cache(model_fn, prompt, 10, cache)

        assert np.array_equal(output[:, :5], prompt)

    def test_cached_generation_matches_naive(self):
        """Cached generation should produce same tokens as naive autoregressive
        generation.

        Naive generation: at each step, re-process the ENTIRE sequence.
        Cached generation: at each step, only process the new token.
        Both should produce the same token sequence.
        """
        d_model, num_heads, vocab_size = 64, 4, 50
        head_dim = d_model // num_heads

        attn = CachedAttention(d_model=d_model, num_heads=num_heads)
        embedding = Embedding(vocab_size, d_model)
        lm_head = Linear(d_model, vocab_size)
        attn.eval()

        # Naive generation (no cache, full recomputation each step)
        prompt = np.random.randint(0, vocab_size, (1, 3))
        max_new_tokens = 8
        naive_sequence = prompt.copy()

        for _ in range(max_new_tokens):
            x = embedding(naive_sequence)
            x = attn(x)  # No cache - full recomputation
            logits = lm_head(x)
            next_token = np.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            naive_sequence = np.concatenate([naive_sequence, next_token], axis=1)

        # Cached generation
        def model_fn(token_ids, cache, start_pos):
            x = embedding(token_ids)
            x = attn(x, cache=cache, layer_idx=0, start_pos=start_pos)
            return lm_head(x)

        cache = KVCache(
            max_batch_size=1, max_seq_len=64, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        cached_sequence = generate_with_cache(model_fn, prompt, max_new_tokens, cache)

        assert np.array_equal(naive_sequence, cached_sequence), (
            f"Naive: {naive_sequence}\nCached: {cached_sequence}"
        )

    def test_generated_tokens_valid(self):
        """Generated tokens should be valid vocabulary indices."""
        d_model, num_heads, vocab_size = 64, 4, 50
        model_fn, _, _, _, head_dim = self._make_simple_model(d_model, num_heads, vocab_size)

        prompt = np.random.randint(0, vocab_size, (1, 5))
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
        prompt = np.random.randint(0, vocab_size, (batch_size, 4))
        cache = KVCache(
            max_batch_size=batch_size, max_seq_len=64, num_heads=num_heads,
            head_dim=head_dim, num_layers=1,
        )

        output = generate_with_cache(model_fn, prompt, 5, cache)
        assert output.shape == (batch_size, 4 + 5)
