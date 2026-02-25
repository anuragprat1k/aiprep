"""
Tests for Exercise 14: Gradient Checkpointing
"""

import pytest
import torch
import torch.nn as nn
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("14_gradient_checkpointing")
CheckpointFunction = _mod.CheckpointFunction
checkpoint = _mod.checkpoint
checkpointed_sequential = _mod.checkpointed_sequential
estimate_memory_savings = _mod.estimate_memory_savings


def _make_layer(in_features=16, out_features=16):
    """Helper to create a simple linear layer for testing."""
    layer = nn.Linear(in_features, out_features)
    return layer


class TestCheckpointFunction:
    """Tests for CheckpointFunction autograd function."""

    def test_forward_matches_direct(self, tolerance):
        """Checkpointed forward should produce same output as direct call."""
        layer = _make_layer()
        x = torch.randn(4, 16)
        expected = layer(x)
        result = CheckpointFunction.apply(layer, x)
        assert torch.allclose(result, expected, **tolerance)

    def test_backward_produces_gradients(self):
        """Backward should produce gradients for the input."""
        layer = _make_layer()
        x = torch.randn(4, 16, requires_grad=True)
        output = CheckpointFunction.apply(layer, x)
        output.sum().backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_gradients_match_direct(self, tolerance):
        """Gradients from checkpointed backward should match direct backward."""
        layer = _make_layer()
        x1 = torch.randn(4, 16, requires_grad=True)
        x2 = x1.clone().detach().requires_grad_(True)

        # Direct
        out1 = layer(x1)
        out1.sum().backward()

        # Checkpointed
        out2 = CheckpointFunction.apply(layer, x2)
        out2.sum().backward()

        assert torch.allclose(x1.grad, x2.grad, **tolerance)

    def test_no_intermediates_saved(self):
        """Checkpointed forward should save only inputs, not intermediates."""
        call_count = [0]
        original_layer = _make_layer()

        def counting_fn(x):
            call_count[0] += 1
            return original_layer(x)

        x = torch.randn(4, 16, requires_grad=True)
        output = CheckpointFunction.apply(counting_fn, x)
        assert call_count[0] == 1  # Forward call

        output.sum().backward()
        assert call_count[0] == 2  # Recomputed during backward


class TestCheckpoint:
    """Tests for checkpoint convenience wrapper."""

    def test_same_as_direct(self, tolerance):
        """checkpoint(fn, x) should produce same result as fn(x)."""
        layer = _make_layer()
        x = torch.randn(4, 16)
        expected = layer(x)
        result = checkpoint(layer, x)
        assert torch.allclose(result, expected, **tolerance)

    def test_gradients_flow(self):
        """Gradients should flow through checkpointed call."""
        layer = _make_layer()
        x = torch.randn(4, 16, requires_grad=True)
        output = checkpoint(layer, x)
        output.sum().backward()
        assert x.grad is not None

    def test_layer_params_get_gradients(self):
        """Layer parameters should receive gradients through checkpoint."""
        layer = _make_layer()
        x = torch.randn(4, 16, requires_grad=True)
        output = checkpoint(layer, x)
        output.sum().backward()
        assert layer.weight.grad is not None
        assert layer.bias.grad is not None


class TestCheckpointedSequential:
    """Tests for checkpointed_sequential."""

    def test_output_matches_sequential(self, tolerance):
        """Output should match applying functions sequentially."""
        layers = [_make_layer() for _ in range(6)]
        x = torch.randn(4, 16)

        # Direct sequential
        expected = x
        for layer in layers:
            expected = layer(expected)

        result = checkpointed_sequential(layers, 3, x)
        assert torch.allclose(result, expected, **tolerance)

    def test_single_segment(self, tolerance):
        """Single segment should still work correctly."""
        layers = [_make_layer() for _ in range(4)]
        x = torch.randn(4, 16)

        expected = x
        for layer in layers:
            expected = layer(expected)

        result = checkpointed_sequential(layers, 1, x)
        assert torch.allclose(result, expected, **tolerance)

    def test_gradients_flow(self):
        """Gradients should flow through all segments."""
        layers = [_make_layer() for _ in range(6)]
        x = torch.randn(4, 16, requires_grad=True)
        output = checkpointed_sequential(layers, 2, x)
        output.sum().backward()
        assert x.grad is not None
        # All layers should have gradients
        for layer in layers:
            assert layer.weight.grad is not None

    def test_many_segments(self, tolerance):
        """Number of segments equal to number of layers."""
        layers = [_make_layer() for _ in range(4)]
        x = torch.randn(4, 16)

        expected = x
        for layer in layers:
            expected = layer(expected)

        result = checkpointed_sequential(layers, 4, x)
        assert torch.allclose(result, expected, **tolerance)


class TestEstimateMemorySavings:
    """Tests for estimate_memory_savings."""

    def test_all_checkpointed(self):
        """Checkpointing all layers should save all activation memory."""
        result = estimate_memory_savings(
            num_layers=10, activation_per_layer_mb=100.0,
            num_checkpointed_layers=10,
        )
        assert result["baseline_mb"] == 1000.0
        assert result["checkpointed_mb"] == 0.0
        assert result["saved_mb"] == 1000.0
        assert abs(result["saved_pct"] - 100.0) < 1e-6

    def test_no_checkpointing(self):
        """No checkpointing should save nothing."""
        result = estimate_memory_savings(
            num_layers=10, activation_per_layer_mb=100.0,
            num_checkpointed_layers=0,
        )
        assert result["saved_mb"] == 0.0
        assert result["saved_pct"] == 0.0
        assert result["extra_compute_pct"] == 0.0

    def test_partial_checkpointing(self):
        """Checkpointing half the layers."""
        result = estimate_memory_savings(
            num_layers=10, activation_per_layer_mb=100.0,
            num_checkpointed_layers=5,
        )
        assert result["baseline_mb"] == 1000.0
        assert result["checkpointed_mb"] == 500.0
        assert result["saved_mb"] == 500.0
        assert abs(result["saved_pct"] - 50.0) < 1e-6
        assert abs(result["extra_compute_pct"] - 50.0) < 1e-6

    def test_returns_all_keys(self):
        """Should return all expected keys."""
        result = estimate_memory_savings(10, 100.0, 5)
        expected_keys = {"baseline_mb", "checkpointed_mb", "saved_mb", "saved_pct", "extra_compute_pct"}
        assert set(result.keys()) == expected_keys
