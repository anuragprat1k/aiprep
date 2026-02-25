"""
Tests for Exercise 15: Quantization
"""

import pytest
import torch
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("15_quantization")
absmax_quantize = _mod.absmax_quantize
absmax_dequantize = _mod.absmax_dequantize
zeropoint_quantize = _mod.zeropoint_quantize
zeropoint_dequantize = _mod.zeropoint_dequantize
per_channel_absmax_quantize = _mod.per_channel_absmax_quantize
quantized_matmul = _mod.quantized_matmul


class TestAbsmaxQuantize:
    """Tests for absmax_quantize."""

    def test_output_dtype(self):
        """Quantized tensor should be int8."""
        x = torch.randn(10)
        x_quant, scale = absmax_quantize(x)
        assert x_quant.dtype == torch.int8

    def test_output_range(self):
        """Quantized values should be in [-127, 127]."""
        x = torch.randn(100)
        x_quant, scale = absmax_quantize(x)
        assert x_quant.min() >= -127
        assert x_quant.max() <= 127

    def test_max_value_maps_to_127(self):
        """The maximum absolute value should map to +/- 127."""
        x = torch.tensor([0.0, 1.0, -2.0, 0.5])
        x_quant, scale = absmax_quantize(x)
        # -2.0 is the absmax, should map to -127
        assert x_quant[2].item() == -127

    def test_shape_preserved(self):
        """Output shape should match input."""
        x = torch.randn(3, 4, 5)
        x_quant, scale = absmax_quantize(x)
        assert x_quant.shape == x.shape

    def test_roundtrip_accuracy(self, loose_tolerance):
        """Quantize then dequantize should be close to original."""
        x = torch.randn(100)
        x_quant, scale = absmax_quantize(x)
        x_approx = absmax_dequantize(x_quant, scale)
        # Should be within ~1% of range
        assert torch.allclose(x, x_approx, atol=0.05)


class TestAbsmaxDequantize:
    """Tests for absmax_dequantize."""

    def test_output_dtype(self):
        """Dequantized tensor should be float."""
        x_quant = torch.tensor([127, -127, 0, 64], dtype=torch.int8)
        scale = torch.tensor(0.01)
        result = absmax_dequantize(x_quant, scale)
        assert result.dtype == torch.float32

    def test_zero_stays_zero(self):
        """Quantized zero should dequantize to zero."""
        x_quant = torch.tensor([0], dtype=torch.int8)
        scale = torch.tensor(0.5)
        result = absmax_dequantize(x_quant, scale)
        assert result.item() == 0.0

    def test_scale_applied(self):
        """Output should be x_quant * scale."""
        x_quant = torch.tensor([10, -20, 30], dtype=torch.int8)
        scale = torch.tensor(0.1)
        result = absmax_dequantize(x_quant, scale)
        expected = torch.tensor([1.0, -2.0, 3.0])
        assert torch.allclose(result, expected, atol=1e-6)

    def test_shape_preserved(self):
        """Output shape should match input."""
        x_quant = torch.randint(-127, 128, (3, 4), dtype=torch.int8)
        scale = torch.tensor(0.01)
        result = absmax_dequantize(x_quant, scale)
        assert result.shape == x_quant.shape


class TestZeropointQuantize:
    """Tests for zeropoint_quantize."""

    def test_output_dtype(self):
        """Quantized tensor should be uint8."""
        x = torch.randn(10)
        x_quant, scale, zp = zeropoint_quantize(x)
        assert x_quant.dtype == torch.uint8

    def test_output_range(self):
        """Quantized values should be in [0, 255]."""
        x = torch.randn(100)
        x_quant, scale, zp = zeropoint_quantize(x)
        assert x_quant.min() >= 0
        assert x_quant.max() <= 255

    def test_min_maps_to_zero(self):
        """Minimum value should map to 0."""
        x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        x_quant, scale, zp = zeropoint_quantize(x)
        assert x_quant[0].item() == 0  # -2.0 is the min

    def test_max_maps_near_255(self):
        """Maximum value should map near the top of the range."""
        x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        x_quant, scale, zp = zeropoint_quantize(x)
        # Max should be the largest quantized value, near 255
        assert x_quant[4].item() >= 250
        assert x_quant[4].item() == x_quant.max().item()

    def test_roundtrip_accuracy(self, loose_tolerance):
        """Quantize-dequantize roundtrip should be close to original."""
        x = torch.randn(100)
        x_quant, scale, zp = zeropoint_quantize(x)
        x_approx = zeropoint_dequantize(x_quant, scale, zp)
        assert torch.allclose(x, x_approx, atol=0.05)


class TestZeropointDequantize:
    """Tests for zeropoint_dequantize."""

    def test_output_dtype(self):
        """Dequantized tensor should be float."""
        x_quant = torch.tensor([0, 128, 255], dtype=torch.uint8)
        scale = torch.tensor(0.01)
        zp = torch.tensor(128.0)
        result = zeropoint_dequantize(x_quant, scale, zp)
        assert result.dtype == torch.float32

    def test_zero_point_maps_to_zero(self):
        """Value equal to zero_point should dequantize to ~0."""
        x_quant = torch.tensor([100], dtype=torch.uint8)
        scale = torch.tensor(0.5)
        zp = torch.tensor(100.0)
        result = zeropoint_dequantize(x_quant, scale, zp)
        assert abs(result.item()) < 1e-6

    def test_formula(self):
        """Should follow (x_quant - zp) * scale."""
        x_quant = torch.tensor([50, 100, 150], dtype=torch.uint8)
        scale = torch.tensor(0.1)
        zp = torch.tensor(100.0)
        result = zeropoint_dequantize(x_quant, scale, zp)
        expected = torch.tensor([-5.0, 0.0, 5.0])
        assert torch.allclose(result, expected, atol=1e-6)

    def test_shape_preserved(self):
        """Output shape should match input."""
        x_quant = torch.randint(0, 256, (3, 4), dtype=torch.uint8)
        result = zeropoint_dequantize(x_quant, torch.tensor(0.01), torch.tensor(128.0))
        assert result.shape == x_quant.shape


class TestPerChannelAbsmaxQuantize:
    """Tests for per_channel_absmax_quantize."""

    def test_output_dtype(self):
        """Quantized weight should be int8."""
        weight = torch.randn(4, 8)
        w_quant, scales = per_channel_absmax_quantize(weight)
        assert w_quant.dtype == torch.int8

    def test_scales_shape(self):
        """Scales should have shape (out_features, 1)."""
        weight = torch.randn(4, 8)
        w_quant, scales = per_channel_absmax_quantize(weight)
        assert scales.shape == (4, 1)

    def test_per_row_independence(self):
        """Different rows should have different scales if they have different ranges."""
        weight = torch.tensor([
            [1.0, 0.0, -1.0, 0.5],
            [10.0, 0.0, -10.0, 5.0],
        ])
        w_quant, scales = per_channel_absmax_quantize(weight)
        assert scales[1].item() > scales[0].item()

    def test_roundtrip_accuracy(self, loose_tolerance):
        """Per-channel roundtrip should be reasonably accurate."""
        weight = torch.randn(8, 16)
        w_quant, scales = per_channel_absmax_quantize(weight)
        w_approx = w_quant.float() * scales
        assert torch.allclose(weight, w_approx, atol=0.1)

    def test_shape_preserved(self):
        """Output shape should match input weight shape."""
        weight = torch.randn(16, 32)
        w_quant, scales = per_channel_absmax_quantize(weight)
        assert w_quant.shape == weight.shape


class TestQuantizedMatmul:
    """Tests for quantized_matmul."""

    def test_output_shape(self):
        """Output should have correct shape."""
        x = torch.randn(4, 8)
        weight = torch.randn(16, 8)
        w_quant, scales = per_channel_absmax_quantize(weight)
        output = quantized_matmul(x, w_quant, scales)
        assert output.shape == (4, 16)

    def test_close_to_float_matmul(self, loose_tolerance):
        """Quantized matmul should approximate float matmul."""
        x = torch.randn(4, 8)
        weight = torch.randn(16, 8)
        expected = x @ weight.T

        w_quant, scales = per_channel_absmax_quantize(weight)
        result = quantized_matmul(x, w_quant, scales)
        assert torch.allclose(result, expected, atol=0.5)

    def test_with_bias(self, loose_tolerance):
        """Should correctly add bias."""
        x = torch.randn(4, 8)
        weight = torch.randn(16, 8)
        bias = torch.randn(16)
        expected = x @ weight.T + bias

        w_quant, scales = per_channel_absmax_quantize(weight)
        result = quantized_matmul(x, w_quant, scales, bias=bias)
        assert torch.allclose(result, expected, atol=0.5)

    def test_without_bias(self):
        """Should work without bias."""
        x = torch.randn(4, 8)
        weight = torch.randn(16, 8)
        w_quant, scales = per_channel_absmax_quantize(weight)
        result = quantized_matmul(x, w_quant, scales, bias=None)
        assert result.shape == (4, 16)

    def test_batched_input(self):
        """Should handle batched input."""
        x = torch.randn(2, 4, 8)
        weight = torch.randn(16, 8)
        w_quant, scales = per_channel_absmax_quantize(weight)
        result = quantized_matmul(x, w_quant, scales)
        assert result.shape == (2, 4, 16)
