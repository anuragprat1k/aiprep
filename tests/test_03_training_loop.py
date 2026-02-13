"""
Tests for Exercise 03: Training Loop

Tests verify training step mechanics, gradient computation, and clipping.
All tests run on CPU only.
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

_mod = _import_exercise("03_training_loop")
SimpleTransformerLM = _mod.SimpleTransformerLM
compute_gradient_norm = _mod.compute_gradient_norm
clip_gradients = _mod.clip_gradients
train_step = _mod.train_step


# ============================================================================
# Helper fixtures
# ============================================================================


@pytest.fixture
def model():
    """Create a small transformer LM for testing."""
    torch.manual_seed(42)
    return SimpleTransformerLM(vocab_size=100, d_model=64, nhead=4, num_layers=1)


@pytest.fixture
def batch():
    """Create a simple training batch."""
    torch.manual_seed(42)
    return {
        "input_ids": torch.randint(0, 100, (4, 16)),
        "labels": torch.randint(0, 100, (4, 16)),
    }


# ============================================================================
# compute_gradient_norm Tests
# ============================================================================


class TestComputeGradientNorm:
    """Tests for gradient norm computation."""

    def test_basic_gradient_norm(self):
        """Compute gradient norm after a backward pass gives a positive float."""
        model = nn.Linear(10, 5)
        x = torch.randn(3, 10)
        loss = model(x).sum()
        loss.backward()

        norm = compute_gradient_norm(model)
        assert isinstance(norm, float)
        assert norm > 0

    def test_against_pytorch(self, tolerance):
        """Gradient norm should match torch.nn.utils.clip_grad_norm_ reference."""
        model = nn.Linear(10, 5)
        x = torch.randn(3, 10)
        loss = model(x).sum()
        loss.backward()

        our_norm = compute_gradient_norm(model)

        # PyTorch reference: clip_grad_norm_ with inf max_norm returns the norm
        params = [p for p in model.parameters() if p.grad is not None]
        ref_norm = torch.nn.utils.clip_grad_norm_(params, float("inf"))

        assert abs(our_norm - ref_norm.item()) < 1e-4

    def test_zero_gradients(self):
        """Norm should be 0 when all gradients are zero."""
        model = nn.Linear(10, 5)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)

        norm = compute_gradient_norm(model)
        assert norm == pytest.approx(0.0, abs=1e-8)

    def test_no_gradients(self):
        """Norm should be 0 when no gradients have been computed."""
        model = nn.Linear(10, 5)
        norm = compute_gradient_norm(model)
        assert norm == pytest.approx(0.0, abs=1e-8)

    def test_known_norm(self):
        """Test with known gradient values: manually set grads and check."""
        model = nn.Linear(3, 2, bias=False)
        # Set gradient to [[1, 0, 0], [0, 1, 0]]
        model.weight.grad = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        # Norm should be sqrt(1^2 + 1^2) = sqrt(2)
        norm = compute_gradient_norm(model)
        assert norm == pytest.approx(math.sqrt(2), abs=1e-5)

    def test_multi_layer_model(self):
        """Gradient norm aggregates across all layers correctly."""
        model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
        x = torch.randn(3, 10)
        loss = model(x).sum()
        loss.backward()

        our_norm = compute_gradient_norm(model)

        # Compare against manually computed norm
        total_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_sq += p.grad.data.norm(2).item() ** 2
        expected = math.sqrt(total_sq)

        assert our_norm == pytest.approx(expected, abs=1e-5)


# ============================================================================
# clip_gradients Tests
# ============================================================================


class TestClipGradients:
    """Tests for gradient clipping."""

    def test_returns_original_norm(self):
        """Should return the pre-clipping gradient norm."""
        model = nn.Linear(10, 5)
        x = torch.randn(3, 10)
        loss = model(x).sum()
        loss.backward()

        original_norm = compute_gradient_norm(model)
        returned_norm = clip_gradients(model, max_norm=0.1)

        assert returned_norm == pytest.approx(original_norm, abs=1e-5)

    def test_clips_when_exceeds(self):
        """After clipping, gradient norm should be <= max_norm."""
        model = nn.Linear(10, 5)
        x = torch.randn(3, 10)
        loss = model(x).sum()
        loss.backward()

        max_norm = 0.1
        clip_gradients(model, max_norm=max_norm)

        clipped_norm = compute_gradient_norm(model)
        assert clipped_norm <= max_norm + 1e-5

    def test_no_clip_when_below(self, tolerance):
        """Gradients should not be modified if norm is below max_norm."""
        model = nn.Linear(10, 5)
        x = torch.randn(3, 10)
        loss = model(x).sum()
        loss.backward()

        # Save original gradients
        original_grads = {
            n: p.grad.clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }

        # Use a very large max_norm so no clipping happens
        clip_gradients(model, max_norm=1e6)

        for n, p in model.named_parameters():
            if p.grad is not None:
                assert torch.allclose(p.grad, original_grads[n], **tolerance)

    def test_against_pytorch(self):
        """Clipped gradients should match torch.nn.utils.clip_grad_norm_ result."""
        # Model 1: our implementation
        torch.manual_seed(123)
        model1 = nn.Linear(10, 5)
        x1 = torch.randn(3, 10)
        loss1 = model1(x1).sum()
        loss1.backward()

        # Model 2: pytorch reference
        torch.manual_seed(123)
        model2 = nn.Linear(10, 5)
        x2 = torch.randn(3, 10)
        loss2 = model2(x2).sum()
        loss2.backward()

        max_norm = 0.5

        our_norm = clip_gradients(model1, max_norm=max_norm)
        ref_norm = torch.nn.utils.clip_grad_norm_(model2.parameters(), max_norm=max_norm)

        assert our_norm == pytest.approx(ref_norm.item(), abs=1e-4)

        # Check that clipped gradients match
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)

    def test_clipping_preserves_direction(self):
        """Clipping should scale gradients uniformly (preserve direction)."""
        model = nn.Linear(10, 5)
        x = torch.randn(3, 10)
        loss = model(x).sum()
        loss.backward()

        # Save pre-clip gradients
        pre_clip = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        max_norm = 0.01  # Force clipping
        clip_gradients(model, max_norm=max_norm)

        # All gradients should be scaled by the same factor
        scale_factors = []
        for n, p in model.named_parameters():
            if p.grad is not None and pre_clip[n].abs().max() > 1e-10:
                # Compute per-element ratio
                ratio = p.grad / pre_clip[n]
                # Filter out near-zero elements
                mask = pre_clip[n].abs() > 1e-8
                if mask.any():
                    ratios = ratio[mask]
                    scale_factors.append(ratios.mean().item())

        # All scale factors should be the same
        if len(scale_factors) > 1:
            for sf in scale_factors[1:]:
                assert sf == pytest.approx(scale_factors[0], rel=1e-4)


# ============================================================================
# train_step Tests
# ============================================================================


class TestTrainStep:
    """Tests for the training step function."""

    def test_returns_dict_with_keys(self, model, batch, device):
        """train_step should return a dict with 'loss' and 'grad_norm' keys."""
        optimizer = torch.optim.Adam(model.parameters())
        result = train_step(model, optimizer, batch, device)

        assert isinstance(result, dict)
        assert "loss" in result
        assert "grad_norm" in result

    def test_loss_is_float(self, model, batch, device):
        """Loss should be a Python float."""
        optimizer = torch.optim.Adam(model.parameters())
        result = train_step(model, optimizer, batch, device)

        assert isinstance(result["loss"], float)

    def test_grad_norm_is_float(self, model, batch, device):
        """Gradient norm should be a Python float."""
        optimizer = torch.optim.Adam(model.parameters())
        result = train_step(model, optimizer, batch, device)

        assert isinstance(result["grad_norm"], float)

    def test_loss_positive(self, model, batch, device):
        """Cross-entropy loss should be positive."""
        optimizer = torch.optim.Adam(model.parameters())
        result = train_step(model, optimizer, batch, device)

        assert result["loss"] > 0

    def test_grad_norm_positive(self, model, batch, device):
        """Gradient norm should be positive after backward pass."""
        optimizer = torch.optim.Adam(model.parameters())
        result = train_step(model, optimizer, batch, device)

        assert result["grad_norm"] > 0

    def test_loss_decreases_over_steps(self, model, batch, device):
        """Loss should decrease over multiple training steps on same batch."""
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        losses = []
        for _ in range(20):
            result = train_step(model, optimizer, batch, device)
            losses.append(result["loss"])

        # Loss at the end should be less than at the start
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: first={losses[0]:.4f}, last={losses[-1]:.4f}"
        )

    def test_parameters_change(self, model, batch, device):
        """Model parameters should change after a training step."""
        optimizer = torch.optim.Adam(model.parameters())

        # Save original parameters
        original_params = {n: p.clone() for n, p in model.named_parameters()}

        train_step(model, optimizer, batch, device)

        # Check at least some parameters changed
        any_changed = False
        for n, p in model.named_parameters():
            if not torch.allclose(p, original_params[n]):
                any_changed = True
                break

        assert any_changed, "No parameters changed after training step"

    def test_model_in_train_mode(self, model, batch, device):
        """Model should be in training mode after train_step."""
        model.eval()  # Start in eval mode
        optimizer = torch.optim.Adam(model.parameters())
        train_step(model, optimizer, batch, device)
        assert model.training, "Model should be in training mode"

    def test_gradients_zeroed_between_steps(self, model, batch, device):
        """Each train_step should zero gradients so they don't accumulate."""
        optimizer = torch.optim.Adam(model.parameters())

        # Run two steps and check that grad_norm is consistent
        result1 = train_step(model, optimizer, batch, device)
        result2 = train_step(model, optimizer, batch, device)

        # If gradients accumulated, the second norm would be roughly double.
        # They should be in the same ballpark (not identical due to weight updates).
        assert result2["grad_norm"] < result1["grad_norm"] * 3, (
            "Gradient norm grew too much between steps -- gradients may not be zeroed"
        )
