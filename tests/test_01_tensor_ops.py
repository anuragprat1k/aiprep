"""
Tests for Exercise 01: Tensor Operations

Tests compare custom implementations against PyTorch reference implementations.
"""

import pytest
import torch
import torch.nn.functional as F
import importlib
import os
import sys

# ---------------------------------------------------------------------------
# Import the exercise module (directory name starts with a digit)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("01_tensor_ops")
softmax = _mod.softmax
layer_norm = _mod.layer_norm
rms_norm = _mod.rms_norm
batched_matrix_multiply = _mod.batched_matrix_multiply


# ============================================================================
# Softmax Tests
# ============================================================================


class TestSoftmax:
    """Tests for numerically stable softmax."""

    def test_basic_1d(self, tolerance):
        """Softmax on a simple 1D tensor matches torch.softmax."""
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        result = softmax(x)
        expected = torch.softmax(x, dim=-1)
        assert torch.allclose(result, expected, **tolerance)

    def test_basic_2d(self, tolerance):
        """Softmax on a 2D tensor along last dimension."""
        x = torch.randn(3, 5)
        result = softmax(x, dim=-1)
        expected = torch.softmax(x, dim=-1)
        assert torch.allclose(result, expected, **tolerance)

    def test_sums_to_one(self):
        """Softmax output should sum to 1 along the specified dimension."""
        x = torch.randn(4, 8)
        result = softmax(x, dim=-1)
        sums = result.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(4), atol=1e-6)

    def test_non_negative(self):
        """Softmax output should be non-negative."""
        x = torch.randn(5, 10)
        result = softmax(x, dim=-1)
        assert (result >= 0).all()

    def test_dim_0(self, tolerance):
        """Softmax along dimension 0."""
        x = torch.randn(4, 5)
        result = softmax(x, dim=0)
        expected = torch.softmax(x, dim=0)
        assert torch.allclose(result, expected, **tolerance)

    def test_numerical_stability_large_values(self, tolerance):
        """Softmax should handle very large values without overflow."""
        x = torch.tensor([1000.0, 1001.0, 1002.0])
        result = softmax(x)
        expected = torch.softmax(x, dim=-1)
        assert torch.allclose(result, expected, **tolerance)
        assert not torch.any(torch.isnan(result))
        assert not torch.any(torch.isinf(result))

    def test_numerical_stability_mixed_extremes(self, tolerance):
        """Softmax should handle mix of very large and very small values."""
        x = torch.tensor([-1000.0, 0.0, 1000.0])
        result = softmax(x)
        expected = torch.softmax(x, dim=-1)
        assert torch.allclose(result, expected, **tolerance)
        assert not torch.any(torch.isnan(result))

    def test_3d_tensor(self, tolerance):
        """Softmax on a 3D tensor (batch of sequences)."""
        x = torch.randn(2, 3, 5)
        result = softmax(x, dim=-1)
        expected = torch.softmax(x, dim=-1)
        assert torch.allclose(result, expected, **tolerance)

    def test_uniform_input(self, tolerance):
        """Equal inputs should give uniform probabilities."""
        x = torch.ones(5)
        result = softmax(x)
        expected = torch.ones(5) / 5
        assert torch.allclose(result, expected, **tolerance)


# ============================================================================
# Layer Norm Tests
# ============================================================================


class TestLayerNorm:
    """Tests for layer normalization."""

    def test_basic_shape(self):
        """Output should have the same shape as input."""
        x = torch.randn(2, 3, 768)
        result = layer_norm(x, (768,))
        assert result.shape == x.shape

    def test_against_pytorch_no_affine(self, tolerance):
        """Compare against PyTorch LayerNorm without affine parameters."""
        x = torch.randn(2, 5, 64)
        result = layer_norm(x, (64,))
        expected = F.layer_norm(x, (64,))
        assert torch.allclose(result, expected, **tolerance)

    def test_against_pytorch_with_affine(self, tolerance):
        """Compare against PyTorch LayerNorm with weight and bias."""
        x = torch.randn(2, 5, 64)
        weight = torch.randn(64)
        bias = torch.randn(64)
        result = layer_norm(x, (64,), weight=weight, bias=bias)
        expected = F.layer_norm(x, (64,), weight=weight, bias=bias)
        assert torch.allclose(result, expected, **tolerance)

    def test_zero_mean_unit_variance(self):
        """After layer norm (no affine), output should have ~0 mean and ~1 var."""
        x = torch.randn(10, 256)
        result = layer_norm(x, (256,))
        # Mean should be near zero, var should be near 1
        assert torch.allclose(result.mean(dim=-1), torch.zeros(10), atol=1e-5)
        assert torch.allclose(
            result.var(dim=-1, unbiased=False), torch.ones(10), atol=1e-4
        )

    def test_multidim_normalized_shape(self, tolerance):
        """Layer norm over multiple trailing dimensions."""
        x = torch.randn(2, 3, 4, 5)
        result = layer_norm(x, (4, 5))
        expected = F.layer_norm(x, (4, 5))
        assert torch.allclose(result, expected, **tolerance)

    def test_constant_input(self, tolerance):
        """Constant input should produce zero output (after mean subtraction)."""
        x = torch.ones(2, 3, 64) * 5.0
        result = layer_norm(x, (64,))
        # Mean is 5, var is 0 -> (5-5)/sqrt(0+eps) = 0
        assert torch.allclose(result, torch.zeros_like(result), atol=1e-3)

    def test_weight_only(self, tolerance):
        """Layer norm with weight but no bias."""
        x = torch.randn(2, 5, 64)
        weight = torch.randn(64)
        result = layer_norm(x, (64,), weight=weight)
        expected = F.layer_norm(x, (64,), weight=weight)
        assert torch.allclose(result, expected, **tolerance)


# ============================================================================
# RMS Norm Tests
# ============================================================================


class TestRMSNorm:
    """Tests for RMS normalization."""

    def test_basic_shape(self):
        """Output should have the same shape as input."""
        x = torch.randn(2, 3, 64)
        weight = torch.ones(64)
        result = rms_norm(x, weight)
        assert result.shape == x.shape

    def test_unit_weight(self, tolerance):
        """With weight=1, rms_norm should just normalize by RMS."""
        x = torch.randn(2, 3, 64)
        weight = torch.ones(64)
        result = rms_norm(x, weight)

        # Manually compute expected
        rms_val = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        expected = x / rms_val
        assert torch.allclose(result, expected, **tolerance)

    def test_with_scaling_weight(self, tolerance):
        """RMS norm with a non-trivial weight tensor."""
        x = torch.randn(2, 3, 64)
        weight = torch.randn(64)
        result = rms_norm(x, weight)

        rms_val = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        expected = (x / rms_val) * weight
        assert torch.allclose(result, expected, **tolerance)

    def test_no_nan_on_zero_input(self):
        """Should not produce NaN for zero input (due to eps)."""
        x = torch.zeros(2, 3, 64)
        weight = torch.ones(64)
        result = rms_norm(x, weight)
        assert not torch.any(torch.isnan(result))

    def test_rms_value(self, tolerance):
        """After RMS norm with unit weight, the RMS of output should be ~1."""
        x = torch.randn(10, 256)
        weight = torch.ones(256)
        result = rms_norm(x, weight)
        output_rms = torch.sqrt(result.pow(2).mean(dim=-1))
        assert torch.allclose(output_rms, torch.ones(10), atol=1e-4)


# ============================================================================
# Batched Matrix Multiply Tests
# ============================================================================


class TestBatchedMatrixMultiply:
    """Tests for batched matrix multiplication."""

    def test_2d(self, tolerance):
        """Standard 2D matrix multiplication."""
        A = torch.randn(3, 4)
        B = torch.randn(4, 5)
        result = batched_matrix_multiply(A, B)
        expected = torch.matmul(A, B)
        assert torch.allclose(result, expected, **tolerance)
        assert result.shape == (3, 5)

    def test_3d_batched(self, tolerance):
        """Batched 3D matrix multiplication."""
        A = torch.randn(2, 3, 4)
        B = torch.randn(2, 4, 5)
        result = batched_matrix_multiply(A, B)
        expected = torch.matmul(A, B)
        assert torch.allclose(result, expected, **tolerance)
        assert result.shape == (2, 3, 5)

    def test_broadcasting_batch_dim(self, tolerance):
        """Broadcasting in batch dimension."""
        A = torch.randn(1, 3, 4)
        B = torch.randn(5, 4, 2)
        result = batched_matrix_multiply(A, B)
        expected = torch.matmul(A, B)
        assert torch.allclose(result, expected, **tolerance)
        assert result.shape == (5, 3, 2)

    def test_4d(self, tolerance):
        """4D batched matmul (common in multi-head attention)."""
        A = torch.randn(2, 8, 10, 64)
        B = torch.randn(2, 8, 64, 10)
        result = batched_matrix_multiply(A, B)
        expected = torch.matmul(A, B)
        assert torch.allclose(result, expected, **tolerance)
        assert result.shape == (2, 8, 10, 10)

    def test_identity_matrix(self, tolerance):
        """Multiplying by identity should return the original matrix."""
        A = torch.randn(3, 4)
        I = torch.eye(4)
        result = batched_matrix_multiply(A, I)
        assert torch.allclose(result, A, **tolerance)

    def test_4d_broadcasting(self, tolerance):
        """4D with broadcasting on different batch dims."""
        A = torch.randn(2, 1, 3, 4)
        B = torch.randn(1, 5, 4, 6)
        result = batched_matrix_multiply(A, B)
        expected = torch.matmul(A, B)
        assert torch.allclose(result, expected, **tolerance)
        assert result.shape == (2, 5, 3, 6)
