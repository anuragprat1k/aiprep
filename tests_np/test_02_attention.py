"""
Tests for NumPy Exercise 02: Multi-Head Attention

Self-contained: verifies properties + a pure-NumPy reference. No torch.
Autograd-flow tests are replaced with finite-difference input-sensitivity
checks (NumPy has no autograd, but a correct forward must be input-sensitive
and finite — the property the original grad test really protected).
"""

import math
import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.np_nn import Linear, softmax
from tests_np.conftest import _import_exercise_np

_mod = _import_exercise_np("02_attention")
scaled_dot_product_attention = _mod.scaled_dot_product_attention
MultiHeadAttention = _mod.MultiHeadAttention
GroupedQueryAttention = _mod.GroupedQueryAttention
MultiHeadLatentAttention = _mod.MultiHeadLatentAttention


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


class TestScaledDotProductAttention:
    def test_output_shape(self):
        B, H, S_q, S_k, D = 2, 4, 10, 12, 64
        q = np.random.randn(B, H, S_q, D)
        k = np.random.randn(B, H, S_k, D)
        v = np.random.randn(B, H, S_k, D)
        output, weights = scaled_dot_product_attention(q, k, v)
        assert output.shape == (B, H, S_q, D)
        assert weights.shape == (B, H, S_q, S_k)

    def test_attention_weights_sum_to_one(self):
        q, k, v = (np.random.randn(2, 4, 8, 64) for _ in range(3))
        _, weights = scaled_dot_product_attention(q, k, v)
        assert np.allclose(weights.sum(axis=-1), 1.0, atol=1e-5)

    def test_attention_weights_non_negative(self):
        q, k, v = (np.random.randn(2, 4, 8, 64) for _ in range(3))
        _, weights = scaled_dot_product_attention(q, k, v)
        assert (weights >= 0).all()

    def test_scaling_factor(self, tolerance):
        d_k = 64
        q = np.random.randn(1, 1, 1, d_k)
        k = np.random.randn(1, 1, 3, d_k)
        v = np.random.randn(1, 1, 3, d_k)
        _, weights = scaled_dot_product_attention(q, k, v)
        scores = q @ np.swapaxes(k, -2, -1) / math.sqrt(d_k)
        assert np.allclose(weights, softmax(scores, axis=-1), **tolerance)

    def test_causal_mask(self):
        S = 5
        q, k, v = (np.random.randn(1, 1, S, 32) for _ in range(3))
        causal = np.tril(np.ones((S, S)))[None, None]
        _, weights = scaled_dot_product_attention(q, k, v, mask=causal)
        upper = np.triu(np.ones((S, S)), k=1).astype(bool)
        assert np.allclose(weights[0, 0][upper], 0.0, atol=1e-6)

    def test_padding_mask(self):
        B, H, S, D = 1, 1, 5, 32
        q, k, v = (np.random.randn(B, H, S, D) for _ in range(3))
        mask = np.array([[[[1, 1, 1, 0, 0]]]], dtype=float)
        _, weights = scaled_dot_product_attention(q, k, v, mask=mask)
        assert np.allclose(weights[:, :, :, 3:], 0.0, atol=1e-6)

    def test_identity_attention(self):
        q = np.ones((1, 1, 3, 64))
        k = np.ones((1, 1, 3, 64))
        v = np.random.randn(1, 1, 3, 64)
        _, weights = scaled_dot_product_attention(q, k, v)
        assert np.allclose(weights, np.ones((1, 1, 3, 3)) / 3.0, atol=1e-5)


class TestMultiHeadAttention:
    def test_output_shape(self):
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        x = np.random.randn(2, 10, 64)
        assert mha(x, x, x).shape == (2, 10, 64)

    def test_different_seq_lengths(self):
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        q = np.random.randn(2, 8, 64)
        kv = np.random.randn(2, 12, 64)
        assert mha(q, kv, kv).shape == (2, 8, 64)

    def test_d_model_divisibility_assertion(self):
        with pytest.raises((AssertionError, ValueError)):
            MultiHeadAttention(d_model=65, num_heads=4)

    def test_has_linear_layers(self):
        mha = MultiHeadAttention(d_model=128, num_heads=8)
        linears = [m for m in mha.modules() if isinstance(m, Linear)]
        assert len(linears) >= 4

    def test_with_causal_mask(self):
        d_model, H, S = 64, 4, 10
        mha = MultiHeadAttention(d_model=d_model, num_heads=H)
        x = np.random.randn(2, S, d_model)
        causal = np.tril(np.ones((S, S)))[None, None]
        out = mha(x, x, x, mask=causal)
        assert out.shape == (2, S, d_model)
        assert np.all(np.isfinite(out))

    def test_input_sensitivity(self):
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        x = np.random.randn(2, 10, 64)
        _finite_and_sensitive(lambda z: mha(z, z, z), x)

    def test_deterministic(self):
        mha = MultiHeadAttention(d_model=64, num_heads=4, dropout=0.0)
        mha.eval()
        x = np.random.randn(2, 10, 64)
        assert np.allclose(mha(x, x, x), mha(x, x, x))

    def test_parameter_count(self):
        d_model = 128
        mha = MultiHeadAttention(d_model=d_model, num_heads=8)
        expected = 4 * (d_model * d_model + d_model)
        assert sum(p.size for p in mha.parameters()) == expected


class TestGroupedQueryAttention:
    def test_output_shape(self):
        gqa = GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=2)
        x = np.random.randn(2, 10, 64)
        assert gqa(x, x, x).shape == (2, 10, 64)

    def test_num_kv_heads_1_is_mqa(self):
        gqa = GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=1)
        x = np.random.randn(2, 10, 64)
        assert gqa(x, x, x).shape == (2, 10, 64)
        d_k = 64 // 8
        kv = sum(p.size for n, p in gqa.named_parameters() if "W_k" in n or "W_v" in n)
        assert kv == 2 * (64 * d_k + d_k)

    def test_num_kv_heads_equals_num_heads_is_mha(self):
        d_model, H = 64, 8
        gqa = GroupedQueryAttention(d_model=d_model, num_heads=H, num_kv_heads=H)
        mha = MultiHeadAttention(d_model=d_model, num_heads=H)
        assert sum(p.size for p in gqa.parameters()) == sum(p.size for p in mha.parameters())

    def test_kv_cache_size_reduction(self):
        d_model, H, KV = 128, 8, 2
        gqa = GroupedQueryAttention(d_model=d_model, num_heads=H, num_kv_heads=KV)
        mha = MultiHeadAttention(d_model=d_model, num_heads=H)
        gqa_kv = sum(p.size for n, p in gqa.named_parameters() if "W_k" in n or "W_v" in n)
        mha_kv = sum(p.size for n, p in mha.named_parameters() if "W_k" in n or "W_v" in n)
        assert gqa_kv < mha_kv

    def test_divisibility_assertion(self):
        with pytest.raises((AssertionError, ValueError)):
            GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=3)

    def test_input_sensitivity(self):
        gqa = GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=2)
        x = np.random.randn(2, 10, 64)
        _finite_and_sensitive(lambda z: gqa(z, z, z), x)

    def test_with_causal_mask(self):
        d_model, H, S = 64, 8, 10
        gqa = GroupedQueryAttention(d_model=d_model, num_heads=H, num_kv_heads=2)
        x = np.random.randn(2, S, d_model)
        causal = np.tril(np.ones((S, S)))[None, None]
        out = gqa(x, x, x, mask=causal)
        assert out.shape == (2, S, d_model)
        assert np.all(np.isfinite(out))


class TestMultiHeadLatentAttention:
    def test_output_shape(self):
        mla = MultiHeadLatentAttention(d_model=64, num_heads=4, d_compress=16)
        x = np.random.randn(2, 10, 64)
        assert mla(x, x, x).shape == (2, 10, 64)

    def test_latent_is_smaller(self):
        d_model, d_c = 128, 32
        mla = MultiHeadLatentAttention(d_model=d_model, num_heads=8, d_compress=d_c)
        down = sum(p.size for n, p in mla.named_parameters() if "W_down_kv" in n)
        assert down == d_model * d_c + d_c

    def test_input_sensitivity(self):
        mla = MultiHeadLatentAttention(d_model=64, num_heads=4, d_compress=16)
        x = np.random.randn(2, 10, 64)
        _finite_and_sensitive(lambda z: mla(z, z, z), x)

    def test_with_causal_mask(self):
        d_model, H, S = 64, 4, 10
        mla = MultiHeadLatentAttention(d_model=d_model, num_heads=H, d_compress=16)
        x = np.random.randn(2, S, d_model)
        causal = np.tril(np.ones((S, S)))[None, None]
        out = mla(x, x, x, mask=causal)
        assert out.shape == (2, S, d_model)
        assert np.all(np.isfinite(out))

    def test_compression_ratio(self):
        d_model, d_c = 128, 32
        mla = MultiHeadLatentAttention(d_model=d_model, num_heads=8, d_compress=d_c)
        mla_kv = sum(
            p.size for n, p in mla.named_parameters()
            if any(k in n for k in ["W_down_kv", "W_up_k", "W_up_v"])
        )
        mha_kv = 2 * (d_model * d_model + d_model)
        assert mla_kv < mha_kv
