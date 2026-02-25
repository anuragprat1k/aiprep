"""
Tests for Exercise 17: Fused Operations
"""

import pytest
import torch
import torch.nn.functional as F
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("17_fused_operations")
fused_masked_softmax = _mod.fused_masked_softmax
fused_bias_gelu = _mod.fused_bias_gelu
fused_residual_layernorm = _mod.fused_residual_layernorm
fused_linear_cross_entropy = _mod.fused_linear_cross_entropy


class TestFusedMaskedSoftmax:
    """Tests for fused_masked_softmax."""

    def test_no_mask_no_scale(self, tolerance):
        """Without mask or scale, should match plain softmax."""
        scores = torch.randn(2, 4, 8, 8)
        result = fused_masked_softmax(scores)
        expected = F.softmax(scores, dim=-1)
        assert torch.allclose(result, expected, **tolerance)

    def test_with_scale(self, tolerance):
        """Scale should be applied before softmax."""
        scores = torch.randn(2, 4, 8, 8)
        scale = 0.125
        result = fused_masked_softmax(scores, scale=scale)
        expected = F.softmax(scores * scale, dim=-1)
        assert torch.allclose(result, expected, **tolerance)

    def test_with_mask(self, tolerance):
        """Masked positions should get ~0 probability."""
        scores = torch.randn(1, 1, 4, 4)
        # Causal mask: lower triangular
        mask = torch.tril(torch.ones(4, 4))
        result = fused_masked_softmax(scores, mask=mask)
        # Upper triangle should be ~0
        assert result[0, 0, 0, 1].item() < 1e-6
        assert result[0, 0, 0, 2].item() < 1e-6
        assert result[0, 0, 0, 3].item() < 1e-6

    def test_with_scale_and_mask(self, tolerance):
        """Both scale and mask together."""
        scores = torch.randn(2, 4, 8, 8)
        mask = torch.tril(torch.ones(8, 8))
        scale = 0.125
        result = fused_masked_softmax(scores, mask=mask, scale=scale)
        # Manual computation
        expected = scores * scale
        expected = expected.masked_fill(mask == 0, -1e9)
        expected = F.softmax(expected, dim=-1)
        assert torch.allclose(result, expected, **tolerance)

    def test_sums_to_one(self):
        """Output should sum to 1 along last dim."""
        scores = torch.randn(2, 4, 8, 8)
        result = fused_masked_softmax(scores, scale=0.125)
        sums = result.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_output_shape(self):
        """Output shape should match input."""
        scores = torch.randn(2, 4, 8, 8)
        result = fused_masked_softmax(scores)
        assert result.shape == scores.shape


class TestFusedBiasGelu:
    """Tests for fused_bias_gelu."""

    def test_matches_separate_ops(self, tolerance):
        """Should match bias add + GELU done separately."""
        x = torch.randn(4, 8, 256)
        bias = torch.randn(256)
        result = fused_bias_gelu(x, bias)
        expected = F.gelu(x + bias)
        assert torch.allclose(result, expected, **tolerance)

    def test_output_shape(self):
        """Output shape should match input."""
        x = torch.randn(4, 8, 256)
        bias = torch.randn(256)
        result = fused_bias_gelu(x, bias)
        assert result.shape == x.shape

    def test_zero_bias(self, tolerance):
        """Zero bias should give plain GELU."""
        x = torch.randn(4, 8, 256)
        bias = torch.zeros(256)
        result = fused_bias_gelu(x, bias)
        expected = F.gelu(x)
        assert torch.allclose(result, expected, **tolerance)

    def test_gelu_properties(self):
        """GELU should be ~0 for large negative, ~x for large positive."""
        x = torch.tensor([-10.0, 10.0])
        bias = torch.tensor([0.0, 0.0])
        result = fused_bias_gelu(x, bias)
        assert result[0].item() < 0.01  # large negative -> ~0
        assert abs(result[1].item() - 10.0) < 0.01  # large positive -> ~x


class TestFusedResidualLayernorm:
    """Tests for fused_residual_layernorm."""

    def test_hidden_is_sum(self, tolerance):
        """hidden should be residual + x."""
        residual = torch.randn(2, 8, 64)
        x = torch.randn(2, 8, 64)
        weight = torch.ones(64)
        bias = torch.zeros(64)
        hidden, normed = fused_residual_layernorm(residual, x, weight, bias)
        assert torch.allclose(hidden, residual + x, **tolerance)

    def test_normed_matches_layernorm(self, tolerance):
        """normed should match F.layer_norm(hidden)."""
        residual = torch.randn(2, 8, 64)
        x = torch.randn(2, 8, 64)
        weight = torch.randn(64)
        bias = torch.randn(64)
        hidden, normed = fused_residual_layernorm(residual, x, weight, bias)
        expected_normed = F.layer_norm(hidden, (64,), weight=weight, bias=bias)
        assert torch.allclose(normed, expected_normed, **tolerance)

    def test_output_shapes(self):
        """Both outputs should match input shape."""
        residual = torch.randn(2, 8, 64)
        x = torch.randn(2, 8, 64)
        weight = torch.ones(64)
        bias = torch.zeros(64)
        hidden, normed = fused_residual_layernorm(residual, x, weight, bias)
        assert hidden.shape == residual.shape
        assert normed.shape == residual.shape

    def test_normed_zero_mean(self):
        """Normed output (with unit weight, zero bias) should have ~0 mean."""
        residual = torch.randn(2, 8, 256)
        x = torch.randn(2, 8, 256)
        weight = torch.ones(256)
        bias = torch.zeros(256)
        hidden, normed = fused_residual_layernorm(residual, x, weight, bias)
        means = normed.mean(dim=-1)
        assert torch.allclose(means, torch.zeros_like(means), atol=1e-5)

    def test_returns_tuple(self):
        """Should return a tuple of two tensors."""
        residual = torch.randn(2, 8, 64)
        x = torch.randn(2, 8, 64)
        weight = torch.ones(64)
        bias = torch.zeros(64)
        result = fused_residual_layernorm(residual, x, weight, bias)
        assert isinstance(result, tuple)
        assert len(result) == 2


class TestFusedLinearCrossEntropy:
    """Tests for fused_linear_cross_entropy."""

    def test_matches_naive(self, tolerance):
        """Should match naive logits + cross_entropy."""
        torch.manual_seed(42)
        batch, seq, d_model, vocab = 2, 8, 64, 100
        hidden = torch.randn(batch, seq, d_model)
        weight = torch.randn(vocab, d_model)
        labels = torch.randint(0, vocab, (batch, seq))

        result = fused_linear_cross_entropy(hidden, weight, labels)

        # Naive approach
        logits = hidden @ weight.T  # (batch, seq, vocab)
        expected = F.cross_entropy(
            logits.reshape(-1, vocab), labels.reshape(-1), reduction='mean'
        )
        assert torch.allclose(result, expected, atol=1e-4, rtol=1e-3)

    def test_with_ignore_index(self, tolerance):
        """Should correctly ignore positions with ignore_index."""
        torch.manual_seed(42)
        batch, seq, d_model, vocab = 2, 8, 64, 100
        hidden = torch.randn(batch, seq, d_model)
        weight = torch.randn(vocab, d_model)
        labels = torch.randint(0, vocab, (batch, seq))
        labels[:, -2:] = -100  # ignore last 2 positions

        result = fused_linear_cross_entropy(hidden, weight, labels, ignore_index=-100)

        logits = hidden @ weight.T
        expected = F.cross_entropy(
            logits.reshape(-1, vocab), labels.reshape(-1),
            ignore_index=-100, reduction='mean'
        )
        assert torch.allclose(result, expected, atol=1e-4, rtol=1e-3)

    def test_scalar_output(self):
        """Loss should be a scalar."""
        batch, seq, d_model, vocab = 2, 8, 64, 100
        hidden = torch.randn(batch, seq, d_model)
        weight = torch.randn(vocab, d_model)
        labels = torch.randint(0, vocab, (batch, seq))
        result = fused_linear_cross_entropy(hidden, weight, labels)
        assert result.dim() == 0  # scalar

    def test_loss_positive(self):
        """Cross-entropy loss should be positive."""
        batch, seq, d_model, vocab = 2, 8, 64, 100
        hidden = torch.randn(batch, seq, d_model)
        weight = torch.randn(vocab, d_model)
        labels = torch.randint(0, vocab, (batch, seq))
        result = fused_linear_cross_entropy(hidden, weight, labels)
        assert result.item() > 0

    def test_all_ignored(self):
        """If all labels are ignored, loss should be 0."""
        batch, seq, d_model, vocab = 2, 8, 64, 100
        hidden = torch.randn(batch, seq, d_model)
        weight = torch.randn(vocab, d_model)
        labels = torch.full((batch, seq), -100, dtype=torch.long)
        result = fused_linear_cross_entropy(hidden, weight, labels)
        assert result.item() == 0.0
