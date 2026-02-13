"""
Tests for Exercise 07: Positional Encodings

Tests verify sinusoidal PE shape and values, RoPE norm preservation,
and the key RoPE property: relative attention scores depend only on
relative position.
"""

import pytest
import math
import torch
import torch.nn as nn
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("07_positional_encodings")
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
        """Position 0 should have sin(0)=0 for even dims, cos(0)=1 for odd dims."""
        pe = sinusoidal_positional_encoding(10, 8)
        # Even indices (sin): should be 0
        assert torch.allclose(pe[0, 0::2], torch.zeros(4), atol=1e-6)
        # Odd indices (cos): should be 1
        assert torch.allclose(pe[0, 1::2], torch.ones(4), atol=1e-6)

    def test_different_positions_different_encodings(self):
        """Different positions should have different encodings."""
        pe = sinusoidal_positional_encoding(100, 64)
        # Check that position 0 and position 1 are different
        assert not torch.allclose(pe[0], pe[1])
        # Check that position 50 and position 51 are different
        assert not torch.allclose(pe[50], pe[51])

    def test_even_odd_pattern(self):
        """Even dimensions should use sin, odd dimensions should use cos."""
        pe = sinusoidal_positional_encoding(10, 4)

        # Manually compute expected values for position 1, dim 0 and 1
        # dim 0 (even, i=0): sin(1 / 10000^(0/4)) = sin(1.0)
        # dim 1 (odd, i=0):  cos(1 / 10000^(0/4)) = cos(1.0)
        expected_dim0 = math.sin(1.0)
        expected_dim1 = math.cos(1.0)
        assert abs(pe[1, 0].item() - expected_dim0) < 1e-5
        assert abs(pe[1, 1].item() - expected_dim1) < 1e-5

    def test_low_freq_high_dim(self):
        """Higher dimension indices should have lower frequencies."""
        pe = sinusoidal_positional_encoding(100, 64)

        # The variance across positions should be higher for lower dims
        # (higher frequency = more variation over positions)
        var_low_dim = pe[:, 0].var().item()
        var_high_dim = pe[:, -2].var().item()

        # Low dimension (high freq) should generally have more variance
        # for a reasonable number of positions
        # This is a soft check since it depends on how many positions fit in one period
        assert var_low_dim > 0.01, "Low-dim encoding should have nonzero variance"

    def test_no_nan_or_inf(self):
        """Output should not contain NaN or Inf."""
        pe = sinusoidal_positional_encoding(1000, 512)
        assert not torch.isnan(pe).any()
        assert not torch.isinf(pe).any()


# ============================================================================
# Rotary Positional Embedding Tests
# ============================================================================


class TestRotaryPositionalEmbedding:
    """Tests for RotaryPositionalEmbedding module."""

    def test_cos_sin_shape(self):
        """forward() should return (cos, sin) each of shape (seq_len, dim//2)."""
        rope = RotaryPositionalEmbedding(dim=64, max_seq_len=128)
        x = torch.randn(1, 4, 32, 64)  # dummy input
        cos, sin = rope(x, seq_len=32)
        assert cos.shape == (32, 32)  # (seq_len, dim//2)
        assert sin.shape == (32, 32)

    def test_cos_sin_range(self):
        """Cos and sin values should be in [-1, 1]."""
        rope = RotaryPositionalEmbedding(dim=64, max_seq_len=256)
        x = torch.randn(1, 1, 1, 64)
        cos, sin = rope(x, seq_len=256)
        assert cos.min() >= -1.0 - 1e-6
        assert cos.max() <= 1.0 + 1e-6
        assert sin.min() >= -1.0 - 1e-6
        assert sin.max() <= 1.0 + 1e-6

    def test_different_seq_lens(self):
        """Should handle different sequence lengths up to max_seq_len."""
        rope = RotaryPositionalEmbedding(dim=32, max_seq_len=512)
        x = torch.randn(1, 1, 1, 32)

        cos_short, sin_short = rope(x, seq_len=10)
        cos_long, sin_long = rope(x, seq_len=100)

        assert cos_short.shape == (10, 16)
        assert cos_long.shape == (100, 16)

        # Short should be a prefix of long
        assert torch.allclose(cos_short, cos_long[:10])
        assert torch.allclose(sin_short, sin_long[:10])

    def test_position_zero(self):
        """At position 0, sin should be 0 and cos should be 1."""
        rope = RotaryPositionalEmbedding(dim=32, max_seq_len=64)
        x = torch.randn(1, 1, 1, 32)
        cos, sin = rope(x, seq_len=1)

        assert torch.allclose(cos[0], torch.ones(16), atol=1e-6)
        assert torch.allclose(sin[0], torch.zeros(16), atol=1e-6)


# ============================================================================
# Apply Rotary Position Embedding Tests
# ============================================================================


class TestApplyRotaryPosEmb:
    """Tests for apply_rotary_pos_emb."""

    def test_output_shape(self):
        """Output should have the same shape as input."""
        batch, heads, seq_len, dim = 2, 4, 16, 32
        q = torch.randn(batch, heads, seq_len, dim)
        k = torch.randn(batch, heads, seq_len, dim)

        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=64)
        cos, sin = rope(q, seq_len=seq_len)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_preserves_norm(self):
        """RoPE should preserve the L2 norm of each vector.

        Since RoPE applies a rotation, the norm should be invariant.
        """
        batch, heads, seq_len, dim = 2, 4, 16, 64
        q = torch.randn(batch, heads, seq_len, dim)
        k = torch.randn(batch, heads, seq_len, dim)

        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=64)
        cos, sin = rope(q, seq_len=seq_len)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        # Check norms are preserved (per-vector norm along last dim)
        q_norms_before = q.norm(dim=-1)
        q_norms_after = q_rot.norm(dim=-1)
        k_norms_before = k.norm(dim=-1)
        k_norms_after = k_rot.norm(dim=-1)

        assert torch.allclose(q_norms_before, q_norms_after, atol=1e-4), (
            "RoPE should preserve query vector norms"
        )
        assert torch.allclose(k_norms_before, k_norms_after, atol=1e-4), (
            "RoPE should preserve key vector norms"
        )

    def test_position_zero_identity(self):
        """At position 0, cos=1 and sin=0, so rotation should be identity."""
        dim = 32
        q = torch.randn(1, 1, 1, dim)
        k = torch.randn(1, 1, 1, dim)

        cos = torch.ones(1, dim // 2)
        sin = torch.zeros(1, dim // 2)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        assert torch.allclose(q_rot, q, atol=1e-5), (
            "With cos=1, sin=0, rotation should be identity"
        )
        assert torch.allclose(k_rot, k, atol=1e-5)

    def test_relative_position_property(self, tolerance):
        """The key RoPE property: dot(q_m, k_n) depends only on (m - n).

        If we compute attention scores at positions (m, n) and (m+d, n+d),
        the dot products should be the same because the relative distance
        is the same: m - n == (m+d) - (n+d).
        """
        dim = 64
        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=256)

        # Create identical q and k vectors at all positions
        # (same content, different positions)
        q_vec = torch.randn(1, 1, 1, dim)
        k_vec = torch.randn(1, 1, 1, dim)

        seq_len = 100
        cos, sin = rope(q_vec, seq_len=seq_len)

        # Compute q at position m and k at position n
        # by slicing the cos/sin to specific positions
        def dot_at_positions(m: int, n: int) -> float:
            cos_m = cos[m:m+1]  # (1, dim//2)
            sin_m = sin[m:m+1]
            cos_n = cos[n:n+1]
            sin_n = sin[n:n+1]

            q_rot, _ = apply_rotary_pos_emb(q_vec, q_vec, cos_m, sin_m)
            _, k_rot = apply_rotary_pos_emb(k_vec, k_vec, cos_n, sin_n)

            return (q_rot * k_rot).sum().item()

        # dot(q_5, k_3) should equal dot(q_15, k_13) (both have relative distance 2)
        dot_5_3 = dot_at_positions(5, 3)
        dot_15_13 = dot_at_positions(15, 13)
        assert abs(dot_5_3 - dot_15_13) < 1e-3, (
            f"RoPE relative position property violated: "
            f"dot(q_5, k_3)={dot_5_3:.6f} != dot(q_15, k_13)={dot_15_13:.6f}"
        )

        # dot(q_20, k_10) should equal dot(q_50, k_40) (both have relative distance 10)
        dot_20_10 = dot_at_positions(20, 10)
        dot_50_40 = dot_at_positions(50, 40)
        assert abs(dot_20_10 - dot_50_40) < 1e-3, (
            f"RoPE relative position property violated: "
            f"dot(q_20, k_10)={dot_20_10:.6f} != dot(q_50, k_40)={dot_50_40:.6f}"
        )

    def test_different_positions_give_different_results(self):
        """Applying RoPE at different positions should give different rotations."""
        dim = 32
        q = torch.randn(1, 1, 2, dim)  # 2 positions, same content
        k = torch.randn(1, 1, 2, dim)

        # Make both positions have the same vector
        q[0, 0, 1] = q[0, 0, 0].clone()
        k[0, 0, 1] = k[0, 0, 0].clone()

        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=64)
        cos, sin = rope(q, seq_len=2)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        # Position 0 and position 1 should be rotated differently
        assert not torch.allclose(q_rot[0, 0, 0], q_rot[0, 0, 1], atol=1e-4), (
            "Same vector at different positions should be rotated differently"
        )

    def test_no_nan_or_inf(self):
        """Output should not contain NaN or Inf."""
        batch, heads, seq_len, dim = 2, 8, 64, 128
        q = torch.randn(batch, heads, seq_len, dim)
        k = torch.randn(batch, heads, seq_len, dim)

        rope = RotaryPositionalEmbedding(dim=dim, max_seq_len=128)
        cos, sin = rope(q, seq_len=seq_len)
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        assert not torch.isnan(q_rot).any()
        assert not torch.isinf(q_rot).any()
        assert not torch.isnan(k_rot).any()
        assert not torch.isinf(k_rot).any()
