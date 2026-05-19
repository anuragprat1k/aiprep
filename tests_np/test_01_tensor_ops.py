"""
Tests for NumPy Exercise 01: Tensor Operations

Self-contained: verifies properties + inline pure-NumPy reference
implementations. No torch anywhere. The original torch test compared against
torch.softmax / F.layer_norm / torch.matmul; here we compare against an
inline NumPy reference computing the same definition.
"""

import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests_np.conftest import _import_exercise_np

_mod = _import_exercise_np("01_tensor_ops")
softmax = _mod.softmax
layer_norm = _mod.layer_norm
rms_norm = _mod.rms_norm
batched_matrix_multiply = _mod.batched_matrix_multiply


# ---------------------------------------------------------------------------
# Inline NumPy references (replace torch.softmax / F.layer_norm / torch.matmul)
# ---------------------------------------------------------------------------


def _ref_softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def _ref_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    dims = tuple(range(-len(normalized_shape), 0))
    mean = np.mean(x, axis=dims, keepdims=True)
    var = np.var(x, axis=dims, keepdims=True)  # biased, matches F.layer_norm
    xh = (x - mean) / np.sqrt(var + eps)
    if weight is not None:
        xh = xh * weight
    if bias is not None:
        xh = xh + bias
    return xh


# ============================================================================
# Softmax Tests
# ============================================================================


class TestSoftmax:
    """Tests for numerically stable softmax."""

    def test_basic_1d(self, tolerance):
        """Softmax on a simple 1D array matches the reference."""
        x = np.array([1.0, 2.0, 3.0, 4.0])
        result = softmax(x)
        expected = _ref_softmax(x, axis=-1)
        assert np.allclose(result, expected, **tolerance)

    def test_basic_2d(self, tolerance):
        """Softmax on a 2D array along last dimension."""
        x = np.random.randn(3, 5)
        result = softmax(x, dim=-1)
        expected = _ref_softmax(x, axis=-1)
        assert np.allclose(result, expected, **tolerance)

    def test_sums_to_one(self):
        """Softmax output should sum to 1 along the specified dimension."""
        x = np.random.randn(4, 8)
        result = softmax(x, dim=-1)
        assert np.allclose(result.sum(axis=-1), np.ones(4), atol=1e-6)

    def test_non_negative(self):
        """Softmax output should be non-negative."""
        x = np.random.randn(5, 10)
        result = softmax(x, dim=-1)
        assert (result >= 0).all()

    def test_dim_0(self, tolerance):
        """Softmax along dimension 0."""
        x = np.random.randn(4, 5)
        result = softmax(x, dim=0)
        expected = _ref_softmax(x, axis=0)
        assert np.allclose(result, expected, **tolerance)

    def test_numerical_stability_large_values(self, tolerance):
        """Softmax should handle very large values without overflow."""
        x = np.array([1000.0, 1001.0, 1002.0])
        result = softmax(x)
        expected = _ref_softmax(x, axis=-1)
        assert np.allclose(result, expected, **tolerance)
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_numerical_stability_mixed_extremes(self, tolerance):
        """Softmax should handle mix of very large and very small values."""
        x = np.array([-1000.0, 0.0, 1000.0])
        result = softmax(x)
        expected = _ref_softmax(x, axis=-1)
        assert np.allclose(result, expected, **tolerance)
        assert not np.any(np.isnan(result))

    def test_3d_tensor(self, tolerance):
        """Softmax on a 3D array (batch of sequences)."""
        x = np.random.randn(2, 3, 5)
        result = softmax(x, dim=-1)
        expected = _ref_softmax(x, axis=-1)
        assert np.allclose(result, expected, **tolerance)

    def test_uniform_input(self, tolerance):
        """Equal inputs should give uniform probabilities."""
        x = np.ones(5)
        result = softmax(x)
        expected = np.ones(5) / 5
        assert np.allclose(result, expected, **tolerance)


# ============================================================================
# Layer Norm Tests
# ============================================================================


class TestLayerNorm:
    """Tests for layer normalization."""

    def test_basic_shape(self):
        """Output should have the same shape as input."""
        x = np.random.randn(2, 3, 768)
        result = layer_norm(x, (768,))
        assert result.shape == x.shape

    def test_against_reference_no_affine(self, tolerance):
        """Compare against the NumPy reference without affine parameters."""
        x = np.random.randn(2, 5, 64)
        result = layer_norm(x, (64,))
        expected = _ref_layer_norm(x, (64,))
        assert np.allclose(result, expected, **tolerance)

    def test_against_reference_with_affine(self, tolerance):
        """Compare against the NumPy reference with weight and bias."""
        x = np.random.randn(2, 5, 64)
        weight = np.random.randn(64)
        bias = np.random.randn(64)
        result = layer_norm(x, (64,), weight=weight, bias=bias)
        expected = _ref_layer_norm(x, (64,), weight=weight, bias=bias)
        assert np.allclose(result, expected, **tolerance)

    def test_zero_mean_unit_variance(self):
        """After layer norm (no affine), output should have ~0 mean, ~1 var."""
        x = np.random.randn(10, 256)
        result = layer_norm(x, (256,))
        assert np.allclose(result.mean(axis=-1), np.zeros(10), atol=1e-5)
        assert np.allclose(result.var(axis=-1), np.ones(10), atol=1e-4)

    def test_multidim_normalized_shape(self, tolerance):
        """Layer norm over multiple trailing dimensions."""
        x = np.random.randn(2, 3, 4, 5)
        result = layer_norm(x, (4, 5))
        expected = _ref_layer_norm(x, (4, 5))
        assert np.allclose(result, expected, **tolerance)

    def test_constant_input(self, tolerance):
        """Constant input should produce zero output (after mean subtraction)."""
        x = np.ones((2, 3, 64)) * 5.0
        result = layer_norm(x, (64,))
        # Mean is 5, var is 0 -> (5-5)/sqrt(0+eps) = 0
        assert np.allclose(result, np.zeros_like(result), atol=1e-3)

    def test_weight_only(self, tolerance):
        """Layer norm with weight but no bias."""
        x = np.random.randn(2, 5, 64)
        weight = np.random.randn(64)
        result = layer_norm(x, (64,), weight=weight)
        expected = _ref_layer_norm(x, (64,), weight=weight)
        assert np.allclose(result, expected, **tolerance)


# ============================================================================
# RMS Norm Tests
# ============================================================================


class TestRMSNorm:
    """Tests for RMS normalization."""

    def test_basic_shape(self):
        """Output should have the same shape as input."""
        x = np.random.randn(2, 3, 64)
        weight = np.ones(64)
        result = rms_norm(x, weight)
        assert result.shape == x.shape

    def test_unit_weight(self, tolerance):
        """With weight=1, rms_norm should just normalize by RMS."""
        x = np.random.randn(2, 3, 64)
        weight = np.ones(64)
        result = rms_norm(x, weight)

        rms_val = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)
        expected = x / rms_val
        assert np.allclose(result, expected, **tolerance)

    def test_with_scaling_weight(self, tolerance):
        """RMS norm with a non-trivial weight array."""
        x = np.random.randn(2, 3, 64)
        weight = np.random.randn(64)
        result = rms_norm(x, weight)

        rms_val = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)
        expected = (x / rms_val) * weight
        assert np.allclose(result, expected, **tolerance)

    def test_no_nan_on_zero_input(self):
        """Should not produce NaN for zero input (due to eps)."""
        x = np.zeros((2, 3, 64))
        weight = np.ones(64)
        result = rms_norm(x, weight)
        assert not np.any(np.isnan(result))

    def test_rms_value(self, tolerance):
        """After RMS norm with unit weight, the RMS of output should be ~1."""
        x = np.random.randn(10, 256)
        weight = np.ones(256)
        result = rms_norm(x, weight)
        output_rms = np.sqrt(np.mean(result ** 2, axis=-1))
        assert np.allclose(output_rms, np.ones(10), atol=1e-4)


# ============================================================================
# Batched Matrix Multiply Tests
# ============================================================================


class TestBatchedMatrixMultiply:
    """Tests for batched matrix multiplication."""

    def test_2d(self, tolerance):
        """Standard 2D matrix multiplication."""
        A = np.random.randn(3, 4)
        B = np.random.randn(4, 5)
        result = batched_matrix_multiply(A, B)
        expected = A @ B
        assert np.allclose(result, expected, **tolerance)
        assert result.shape == (3, 5)

    def test_3d_batched(self, tolerance):
        """Batched 3D matrix multiplication."""
        A = np.random.randn(2, 3, 4)
        B = np.random.randn(2, 4, 5)
        result = batched_matrix_multiply(A, B)
        expected = A @ B
        assert np.allclose(result, expected, **tolerance)
        assert result.shape == (2, 3, 5)

    def test_broadcasting_batch_dim(self, tolerance):
        """Broadcasting in batch dimension."""
        A = np.random.randn(1, 3, 4)
        B = np.random.randn(5, 4, 2)
        result = batched_matrix_multiply(A, B)
        expected = A @ B
        assert np.allclose(result, expected, **tolerance)
        assert result.shape == (5, 3, 2)

    def test_4d(self, tolerance):
        """4D batched matmul (common in multi-head attention)."""
        A = np.random.randn(2, 8, 10, 64)
        B = np.random.randn(2, 8, 64, 10)
        result = batched_matrix_multiply(A, B)
        expected = A @ B
        assert np.allclose(result, expected, **tolerance)
        assert result.shape == (2, 8, 10, 10)

    def test_identity_matrix(self, tolerance):
        """Multiplying by identity should return the original matrix."""
        A = np.random.randn(3, 4)
        I = np.eye(4)
        result = batched_matrix_multiply(A, I)
        assert np.allclose(result, A, **tolerance)

    def test_4d_broadcasting(self, tolerance):
        """4D with broadcasting on different batch dims."""
        A = np.random.randn(2, 1, 3, 4)
        B = np.random.randn(1, 5, 4, 6)
        result = batched_matrix_multiply(A, B)
        expected = A @ B
        assert np.allclose(result, expected, **tolerance)
        assert result.shape == (2, 5, 3, 6)
