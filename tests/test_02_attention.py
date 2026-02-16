"""
Tests for Exercise 02: Multi-Head Attention

Tests verify the attention implementation against known properties
and PyTorch reference behavior.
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

_mod = _import_exercise("02_attention")
scaled_dot_product_attention = _mod.scaled_dot_product_attention
MultiHeadAttention = _mod.MultiHeadAttention
GroupedQueryAttention = _mod.GroupedQueryAttention
MultiHeadLatentAttention = _mod.MultiHeadLatentAttention


# ============================================================================
# Scaled Dot-Product Attention Tests
# ============================================================================


class TestScaledDotProductAttention:
    """Tests for scaled dot-product attention."""

    def test_output_shape(self):
        """Output shape should match (batch, heads, seq_q, d_v)."""
        B, H, S_q, S_k, D = 2, 4, 10, 12, 64
        q = torch.randn(B, H, S_q, D)
        k = torch.randn(B, H, S_k, D)
        v = torch.randn(B, H, S_k, D)
        output, weights = scaled_dot_product_attention(q, k, v)
        assert output.shape == (B, H, S_q, D)
        assert weights.shape == (B, H, S_q, S_k)

    def test_attention_weights_sum_to_one(self):
        """Attention weights should sum to 1 along the key dimension."""
        q = torch.randn(2, 4, 8, 64)
        k = torch.randn(2, 4, 8, 64)
        v = torch.randn(2, 4, 8, 64)
        _, weights = scaled_dot_product_attention(q, k, v)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_attention_weights_non_negative(self):
        """Attention weights should be non-negative (softmax output)."""
        q = torch.randn(2, 4, 8, 64)
        k = torch.randn(2, 4, 8, 64)
        v = torch.randn(2, 4, 8, 64)
        _, weights = scaled_dot_product_attention(q, k, v)
        assert (weights >= 0).all()

    def test_scaling_factor(self, tolerance):
        """Verify that the scaling factor sqrt(d_k) is applied."""
        d_k = 64
        q = torch.randn(1, 1, 1, d_k)
        k = torch.randn(1, 1, 3, d_k)
        v = torch.randn(1, 1, 3, d_k)

        output, weights = scaled_dot_product_attention(q, k, v)

        # Manually compute expected weights
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        expected_weights = F.softmax(scores, dim=-1)
        assert torch.allclose(weights, expected_weights, **tolerance)

    def test_causal_mask(self):
        """Causal mask should prevent attending to future positions."""
        seq_len = 5
        q = torch.randn(1, 1, seq_len, 32)
        k = torch.randn(1, 1, seq_len, 32)
        v = torch.randn(1, 1, seq_len, 32)

        # Causal mask: lower triangular (True=keep, False=mask)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)

        _, weights = scaled_dot_product_attention(q, k, v, mask=causal_mask)

        # Upper triangle of attention weights should be ~0
        upper_triangle = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        masked_weights = weights[0, 0][upper_triangle]
        assert torch.allclose(masked_weights, torch.zeros_like(masked_weights), atol=1e-6)

    def test_padding_mask(self):
        """Padding mask should zero out attention to padded positions."""
        B, H, S, D = 1, 1, 5, 32
        q = torch.randn(B, H, S, D)
        k = torch.randn(B, H, S, D)
        v = torch.randn(B, H, S, D)

        # Mask: last 2 positions are padding
        mask = torch.tensor([[[[1, 1, 1, 0, 0]]]], dtype=torch.float)

        _, weights = scaled_dot_product_attention(q, k, v, mask=mask)

        # Attention to padded positions should be ~0
        assert torch.allclose(weights[:, :, :, 3:], torch.zeros(B, H, S, 2), atol=1e-6)

    def test_identity_attention(self, tolerance):
        """When Q=K, attention should be roughly uniform (for orthogonal V)."""
        # If all queries are equal, attention weights should be uniform
        q = torch.ones(1, 1, 3, 64)
        k = torch.ones(1, 1, 3, 64)
        v = torch.randn(1, 1, 3, 64)

        _, weights = scaled_dot_product_attention(q, k, v)
        expected_uniform = torch.ones(1, 1, 3, 3) / 3.0
        assert torch.allclose(weights, expected_uniform, atol=1e-5)


# ============================================================================
# Multi-Head Attention Tests
# ============================================================================


class TestMultiHeadAttention:
    """Tests for the MultiHeadAttention module."""

    def test_output_shape(self):
        """Output shape should be (batch, seq_len, d_model)."""
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 10, 64)
        output = mha(x, x, x)
        assert output.shape == (2, 10, 64)

    def test_different_seq_lengths(self):
        """Q and K/V can have different sequence lengths."""
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        q = torch.randn(2, 8, 64)
        kv = torch.randn(2, 12, 64)
        output = mha(q, kv, kv)
        assert output.shape == (2, 8, 64)

    def test_d_model_divisibility_assertion(self):
        """Should raise an error if d_model is not divisible by num_heads."""
        with pytest.raises((AssertionError, ValueError)):
            MultiHeadAttention(d_model=65, num_heads=4)

    def test_has_linear_layers(self):
        """MHA should have four linear projection layers."""
        mha = MultiHeadAttention(d_model=128, num_heads=8)
        # Check that there are linear layers (W_q, W_k, W_v, W_o)
        linear_layers = [m for m in mha.modules() if isinstance(m, nn.Linear)]
        assert len(linear_layers) >= 4, "Expected at least 4 Linear layers (W_q, W_k, W_v, W_o)"

    def test_with_causal_mask(self):
        """MHA with a causal mask should not produce NaN/Inf."""
        d_model, num_heads, seq_len = 64, 4, 10
        mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
        x = torch.randn(2, seq_len, d_model)

        # Causal mask: (1, 1, seq_len, seq_len)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
        output = mha(x, x, x, mask=causal_mask)

        assert output.shape == (2, seq_len, d_model)
        assert not torch.any(torch.isnan(output))
        assert not torch.any(torch.isinf(output))

    def test_gradients_flow(self):
        """Gradients should flow through the MHA module."""
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 10, 64, requires_grad=True)
        output = mha(x, x, x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_self_attention_deterministic(self):
        """Same input should produce same output (no randomness in eval mode)."""
        mha = MultiHeadAttention(d_model=64, num_heads=4, dropout=0.0)
        mha.eval()
        x = torch.randn(2, 10, 64)
        output1 = mha(x, x, x)
        output2 = mha(x, x, x)
        assert torch.allclose(output1, output2)

    def test_parameter_count(self):
        """Verify the expected number of parameters."""
        d_model = 128
        mha = MultiHeadAttention(d_model=d_model, num_heads=8)
        # 4 linear layers: W_q, W_k, W_v, W_o, each d_model x d_model + bias
        expected_params = 4 * (d_model * d_model + d_model)
        actual_params = sum(p.numel() for p in mha.parameters())
        assert actual_params == expected_params, (
            f"Expected {expected_params} parameters, got {actual_params}"
        )


# ============================================================================
# Grouped-Query Attention Tests
# ============================================================================


class TestGroupedQueryAttention:
    """Tests for the GroupedQueryAttention module."""

    def test_output_shape(self):
        """Output shape should be (batch, seq_len, d_model)."""
        gqa = GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=2)
        x = torch.randn(2, 10, 64)
        output = gqa(x, x, x)
        assert output.shape == (2, 10, 64)

    def test_num_kv_heads_1_is_mqa(self):
        """With num_kv_heads=1, GQA degenerates to Multi-Query Attention."""
        gqa = GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=1)
        x = torch.randn(2, 10, 64)
        output = gqa(x, x, x)
        assert output.shape == (2, 10, 64)
        # K, V projections should have (d_model * d_k) = (64 * 8) = 512 params + 8 bias
        d_k = 64 // 8  # 8
        kv_params = sum(p.numel() for name, p in gqa.named_parameters()
                        if 'W_k' in name or 'W_v' in name)
        expected_kv_params = 2 * (64 * d_k + d_k)  # 2 layers, each (d_model, d_k) + bias
        assert kv_params == expected_kv_params

    def test_num_kv_heads_equals_num_heads_is_mha(self):
        """With num_kv_heads == num_heads, GQA should match MHA parameter count."""
        d_model, num_heads = 64, 8
        gqa = GroupedQueryAttention(d_model=d_model, num_heads=num_heads, num_kv_heads=num_heads)
        mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
        gqa_params = sum(p.numel() for p in gqa.parameters())
        mha_params = sum(p.numel() for p in mha.parameters())
        assert gqa_params == mha_params, (
            f"GQA with num_kv_heads==num_heads should have same param count as MHA. "
            f"GQA: {gqa_params}, MHA: {mha_params}"
        )

    def test_kv_cache_size_reduction(self):
        """K,V projection parameters should be smaller than MHA's."""
        d_model, num_heads, num_kv_heads = 128, 8, 2
        gqa = GroupedQueryAttention(d_model=d_model, num_heads=num_heads, num_kv_heads=num_kv_heads)
        mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

        gqa_kv_params = sum(p.numel() for name, p in gqa.named_parameters()
                            if 'W_k' in name or 'W_v' in name)
        mha_kv_params = sum(p.numel() for name, p in mha.named_parameters()
                            if 'W_k' in name or 'W_v' in name)
        assert gqa_kv_params < mha_kv_params, (
            f"GQA KV params ({gqa_kv_params}) should be less than MHA KV params ({mha_kv_params})"
        )

    def test_divisibility_assertion(self):
        """num_heads must be divisible by num_kv_heads."""
        with pytest.raises((AssertionError, ValueError)):
            GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=3)

    def test_gradients_flow(self):
        """Gradients should flow through the GQA module."""
        gqa = GroupedQueryAttention(d_model=64, num_heads=8, num_kv_heads=2)
        x = torch.randn(2, 10, 64, requires_grad=True)
        output = gqa(x, x, x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_with_causal_mask(self):
        """GQA with a causal mask should not produce NaN/Inf."""
        d_model, num_heads, seq_len = 64, 8, 10
        gqa = GroupedQueryAttention(d_model=d_model, num_heads=num_heads, num_kv_heads=2)
        x = torch.randn(2, seq_len, d_model)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
        output = gqa(x, x, x, mask=causal_mask)
        assert output.shape == (2, seq_len, d_model)
        assert not torch.any(torch.isnan(output))
        assert not torch.any(torch.isinf(output))


# ============================================================================
# Multi-Head Latent Attention Tests
# ============================================================================


class TestMultiHeadLatentAttention:
    """Tests for the MultiHeadLatentAttention module."""

    def test_output_shape(self):
        """Output shape should be (batch, seq_len, d_model)."""
        mla = MultiHeadLatentAttention(d_model=64, num_heads=4, d_compress=16)
        x = torch.randn(2, 10, 64)
        output = mla(x, x, x)
        assert output.shape == (2, 10, 64)

    def test_latent_is_smaller(self):
        """The down-projection should produce a smaller latent dimension."""
        d_model, d_compress = 128, 32
        mla = MultiHeadLatentAttention(d_model=d_model, num_heads=8, d_compress=d_compress)
        # W_down_kv should be (d_model, d_compress) — much smaller than (d_model, d_model)
        down_params = sum(p.numel() for name, p in mla.named_parameters()
                          if 'W_down_kv' in name)
        # d_model * d_compress + d_compress (weight + bias)
        expected = d_model * d_compress + d_compress
        assert down_params == expected, (
            f"W_down_kv should have {expected} params, got {down_params}"
        )

    def test_gradients_flow(self):
        """Gradients should flow through the MLA module."""
        mla = MultiHeadLatentAttention(d_model=64, num_heads=4, d_compress=16)
        x = torch.randn(2, 10, 64, requires_grad=True)
        output = mla(x, x, x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_with_causal_mask(self):
        """MLA with a causal mask should not produce NaN/Inf."""
        d_model, num_heads, seq_len = 64, 4, 10
        mla = MultiHeadLatentAttention(d_model=d_model, num_heads=num_heads, d_compress=16)
        x = torch.randn(2, seq_len, d_model)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
        output = mla(x, x, x, mask=causal_mask)
        assert output.shape == (2, seq_len, d_model)
        assert not torch.any(torch.isnan(output))
        assert not torch.any(torch.isinf(output))

    def test_compression_ratio(self):
        """MLA should have fewer KV-path params than standard MHA projections."""
        d_model, d_compress = 128, 32
        mla = MultiHeadLatentAttention(d_model=d_model, num_heads=8, d_compress=d_compress)

        # MLA KV path: W_down_kv (d_model -> d_compress) + W_up_k + W_up_v (d_compress -> d_model)
        mla_kv_params = sum(
            p.numel() for name, p in mla.named_parameters()
            if any(k in name for k in ['W_down_kv', 'W_up_k', 'W_up_v'])
        )
        # MHA KV path: W_k + W_v (d_model -> d_model each)
        mha_kv_params = 2 * (d_model * d_model + d_model)
        assert mla_kv_params < mha_kv_params, (
            f"MLA KV params ({mla_kv_params}) should be less than MHA KV params ({mha_kv_params})"
        )
