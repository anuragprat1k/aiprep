"""
Tests for NumPy Exercise 07: Positional Encodings

Self-contained: verifies sinusoidal PE shape/values against an inline NumPy
reference, RoPE norm preservation, and the key RoPE property (relative
attention scores depend only on relative position). No torch anywhere.

The torch grad-flow intent ("a correct forward must respond to its input")
is covered by the norm/relative-position/sensitivity property checks.
"""

import math
import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests_np.conftest import _import_exercise_np

_mod = _import_exercise_np("07_positional_encodings")
sinusoidal_positional_encoding = _mod.sinusoidal_positional_encoding
RotaryPositionalEmbedding = _mod.RotaryPositionalEmbedding
apply_rotary_pos_emb = _mod.apply_rotary_pos_emb


# ============================================================================
# Sinusoidal Positional Encoding Tests
# ============================================================================


class TestSinusoidalPositionalEncoding:
    """Tests for sinusoidal positional encoding."""

    def test_output_shape(self):
        """Output should be (max_len, d_model)."""
        pe = sinusoidal_positional_encoding(100, 64)
        assert pe.shape == (100, 64)

    def test_different_shapes(self):
        """Should work with various max_len and d_model."""
        for max_len, d_model in [(50, 32), (200, 128), (1, 16)]:
            pe = sinusoidal_positional_encoding(max_len, d_model)
            assert pe.shape == (max_len, d_model)

    def test_value_range(self):
        """All values should be in [-1, 1] (sin and cos range)."""
        pe = sinusoidal_positional_encoding(100, 64)
        assert pe.min() >= -1.0 - 1e-6
        assert pe.max() <= 1.0 + 1e-6

    def test_position_zero(self):
        """Position 0: sin(0)=0 for even dims, cos(0)=1 for odd dims."""
        pe = sinusoidal_positional_encoding(10, 8)
        assert np.allclose(pe[0, 0::2], np.zeros(4), atol=1e-6)
        assert np.allclose(pe[0, 1::2], np.ones(4), atol=1e-6)

    def test_different_positions_different_encodings(self):
        """Different positions should have different encodings."""
        pe = sinusoidal_positional_encoding(100, 64)
        assert not np.allclose(pe[0], pe[1])
        assert not np.allclose(pe[50], pe[51])

    def test_even_odd_pattern(self):
        """Even dims use sin, odd dims use cos."""
        pe = sinusoidal_positional_encoding(10, 4)
        # dim 0 (even, i=0): sin(1 / 10000^(0/4)) = sin(1.0)
        # dim 1 (odd,  i=0): cos(1 / 10000^(0/4)) = cos(1.0)
        expected_dim0 = math.sin(1.0)
        expected_dim1 = math.cos(1.0)
        assert abs(float(pe[1, 0]) - expected_dim0) < 1e-5
        assert abs(float(pe[1, 1]) - expected_dim1) < 1e-5

    def test_matches_reference_table(self, tolerance):
        """Full table should match an inline NumPy reference computation."""
        max_len, d_model = 30, 16
        pe = sinusoidal_positional_encoding(max_len, d_model)

        pos = np.arange(max_len, dtype=np.float64)[:, None]
        i = np.arange(0, d_model, 2, dtype=np.float64)
        div = 10000.0 ** (i / d_model)
        angles = pos / div
        ref = np.zeros((max_len, d_model))
        ref[:, 0::2] = np.sin(angles)
        ref[:, 1::2] = np.cos(angles)

        assert np.allclose(pe, ref, **tolerance)

    def test_low_freq_high_dim(self):
        """Lower dims (high freq) should have nonzero variance over positions."""
        pe = sinusoidal_positional_encoding(100, 64)
        var_low_dim = float(pe[:, 0].var())
        assert var_low_dim > 0.01, "Low-dim encoding should have nonzero variance"

    def test_no_nan_or_inf(self):
        """Output should not contain NaN or Inf."""
        pe = sinusoidal_positional_encoding(1000, 512)
        assert not np.isnan(pe).any()
        assert not np.isinf(pe).any()


# ============================================================================
# Rotary Positional Embedding Tests
# ============================================================================


class TestRotaryPositionalEmbedding:
    """Tests for RotaryPositionalEmbedding module."""

    def test_cos_sin_shape(self):
        """forward() returns (cos, sin) each of shape (seq_len, dim//2)."""
        rope = RotaryPositionalEmbedding(dim=64, max_seq_len=128)
        x = np.random.randn(1, 4, 32, 64)
        cos, sin = rope(x, seq_len=32)
        assert cos.shape == (32, 32)
        assert sin.shape == (32, 32)

    def test_cos_sin_range(self):
        """Cos and sin values should be in [-1, 1]."""
        rope = RotaryPositionalEmbedding(dim=64, max_seq_len=256)
        x = np.random.randn(1, 1, 1, 64)
        cos, sin = rope(x, seq_len=256)
        assert cos.min() >= -1.0 - 1e-6
        assert cos.max() <= 1.0 + 1e-6
        assert sin.min() >= -1.0 - 1e-6
        assert sin.max() <= 1.0 + 1e-6

    def test_different_seq_lens(self):
        """Should handle different seq lengths; short is a prefix of long."""
        rope = RotaryPositionalEmbedding(dim=32, max_seq_len=512)
        x = np.random.randn(1, 1, 1, 32)

        cos_short, sin_short = rope(x, seq_len=10)
        cos_long, sin_long = rope(x, seq_len=100)

        assert cos_short.shape == (10, 16)
        assert cos_long.shape == (100, 16)

        assert np.allclose(cos_short, cos_long[:10])
        assert np.allclose(sin_short, sin_long[:10])

    def test_position_zero(self):
        """At position 0, sin should be 0 and cos should be 1."""
        rope = RotaryPositionalEmbedding(dim=32, max_seq_len=64)
        x = np.random.randn(1, 1, 1, 32)
        cos, sin = rope(x, seq_len=1)

        assert np.allclose(cos[0], np.ones(16), atol=1e-6)
        assert np.allclose(sin[0], np.zeros(16), atol=1e-6)

    def test_buffers_not_parameters(self):
        """cos/sin/inv_freq are buffers — they must not be in .parameters()."""
        rope = RotaryPositionalEmbedding(dim=32, max_seq_len=64)
        assert sum(p.size for p in rope.parameters()) == 0


# ============================================================================
# Apply Rotary Position Embedding Tests
# ============================================================================


class TestApplyRotaryPosEmb:
    """Tests for apply_rotary_pos_emb."""

    def test_output_shape(self):
        """Output should have the same shape as input."""
        batch, heads, seq_len, dim = 2, 4, 16, 32
        q = np.random.randn(batch, heads, seq_len, dim)
        k = np.random.randn(batch, heads, seq_len, dim)

        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=64)
        cos, sin = rope(q, seq_len=seq_len)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_preserves_norm(self):
        """RoPE applies a rotation, so per-vector L2 norm is invariant."""
        batch, heads, seq_len, dim = 2, 4, 16, 64
        q = np.random.randn(batch, heads, seq_len, dim)
        k = np.random.randn(batch, heads, seq_len, dim)

        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=64)
        cos, sin = rope(q, seq_len=seq_len)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        q_norms_before = np.linalg.norm(q, axis=-1)
        q_norms_after = np.linalg.norm(q_rot, axis=-1)
        k_norms_before = np.linalg.norm(k, axis=-1)
        k_norms_after = np.linalg.norm(k_rot, axis=-1)

        assert np.allclose(q_norms_before, q_norms_after, atol=1e-4), (
            "RoPE should preserve query vector norms"
        )
        assert np.allclose(k_norms_before, k_norms_after, atol=1e-4), (
            "RoPE should preserve key vector norms"
        )

    def test_position_zero_identity(self):
        """At position 0, cos=1 and sin=0 -> rotation is identity."""
        dim = 32
        q = np.random.randn(1, 1, 1, dim)
        k = np.random.randn(1, 1, 1, dim)

        cos = np.ones((1, dim // 2))
        sin = np.zeros((1, dim // 2))

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        assert np.allclose(q_rot, q, atol=1e-5), (
            "With cos=1, sin=0, rotation should be identity"
        )
        assert np.allclose(k_rot, k, atol=1e-5)

    def test_relative_position_property(self, tolerance):
        """Key RoPE property: dot(q_m, k_n) depends only on (m - n)."""
        dim = 64
        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=256)

        q_vec = np.random.randn(1, 1, 1, dim)
        k_vec = np.random.randn(1, 1, 1, dim)

        seq_len = 100
        cos, sin = rope(q_vec, seq_len=seq_len)

        def dot_at_positions(m: int, n: int) -> float:
            cos_m = cos[m:m + 1]
            sin_m = sin[m:m + 1]
            cos_n = cos[n:n + 1]
            sin_n = sin[n:n + 1]

            q_rot, _ = apply_rotary_pos_emb(q_vec, q_vec, cos_m, sin_m)
            _, k_rot = apply_rotary_pos_emb(k_vec, k_vec, cos_n, sin_n)

            return float((q_rot * k_rot).sum())

        dot_5_3 = dot_at_positions(5, 3)
        dot_15_13 = dot_at_positions(15, 13)
        assert abs(dot_5_3 - dot_15_13) < 1e-3, (
            f"RoPE relative position property violated: "
            f"dot(q_5, k_3)={dot_5_3:.6f} != dot(q_15, k_13)={dot_15_13:.6f}"
        )

        dot_20_10 = dot_at_positions(20, 10)
        dot_50_40 = dot_at_positions(50, 40)
        assert abs(dot_20_10 - dot_50_40) < 1e-3, (
            f"RoPE relative position property violated: "
            f"dot(q_20, k_10)={dot_20_10:.6f} != dot(q_50, k_40)={dot_50_40:.6f}"
        )

    def test_different_positions_give_different_results(self):
        """Same vector at different positions should rotate differently."""
        dim = 32
        q = np.random.randn(1, 1, 2, dim)
        k = np.random.randn(1, 1, 2, dim)

        q[0, 0, 1] = q[0, 0, 0].copy()
        k[0, 0, 1] = k[0, 0, 0].copy()

        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=64)
        cos, sin = rope(q, seq_len=2)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        assert not np.allclose(q_rot[0, 0, 0], q_rot[0, 0, 1], atol=1e-4), (
            "Same vector at different positions should be rotated differently"
        )

    def test_no_nan_or_inf(self):
        """Output should not contain NaN or Inf."""
        batch, heads, seq_len, dim = 2, 8, 64, 128
        q = np.random.randn(batch, heads, seq_len, dim)
        k = np.random.randn(batch, heads, seq_len, dim)

        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=128)
        cos, sin = rope(q, seq_len=seq_len)
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        assert not np.isnan(q_rot).any()
        assert not np.isinf(q_rot).any()
        assert not np.isnan(k_rot).any()
        assert not np.isinf(k_rot).any()
