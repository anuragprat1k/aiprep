"""
Tests for Exercise 05: Optimizers

Tests verify custom optimizer implementations match PyTorch reference
implementations and that the LR schedule produces correct values.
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

_mod = _import_exercise("05_optimizers")
SGDWithMomentum = _mod.SGDWithMomentum
AdamW = _mod.AdamW
cosine_lr_schedule = _mod.cosine_lr_schedule


# ============================================================================
# SGD With Momentum Tests
# ============================================================================


class TestSGDWithMomentum:
    """Tests for SGD with momentum optimizer."""

    def test_basic_step(self, tolerance):
        """SGD should update parameters in the direction of the gradient."""
        w = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        opt = SGDWithMomentum([w], lr=0.1, momentum=0.0)

        # Compute a simple loss and backward
        loss = (w ** 2).sum()
        loss.backward()

        opt.step()

        # Without momentum, update is: w = w - lr * grad
        # grad = 2 * [1, 2, 3] = [2, 4, 6]
        # new_w = [1, 2, 3] - 0.1 * [2, 4, 6] = [0.8, 1.6, 2.4]
        expected = torch.tensor([0.8, 1.6, 2.4])
        assert torch.allclose(w.data, expected, **tolerance)

    def test_momentum_accumulates(self, tolerance):
        """Momentum should accumulate velocity across steps."""
        w = torch.tensor([1.0], requires_grad=True)
        opt = SGDWithMomentum([w], lr=0.1, momentum=0.9)

        # Step 1: constant gradient = 2.0
        loss = (w ** 2).sum()
        loss.backward()
        opt.step()
        opt.zero_grad()

        # v1 = 0.9 * 0 + 2.0 = 2.0, w1 = 1.0 - 0.1 * 2.0 = 0.8
        assert torch.allclose(w.data, torch.tensor([0.8]), **tolerance)

        # Step 2: new gradient at w=0.8 is 1.6
        loss = (w ** 2).sum()
        loss.backward()
        opt.step()

        # v2 = 0.9 * 2.0 + 1.6 = 3.4, w2 = 0.8 - 0.1 * 3.4 = 0.46
        assert torch.allclose(w.data, torch.tensor([0.46]), **tolerance)

    def test_zero_grad(self):
        """zero_grad should clear all gradients."""
        w = torch.tensor([1.0, 2.0], requires_grad=True)
        opt = SGDWithMomentum([w], lr=0.01)

        loss = w.sum()
        loss.backward()
        assert w.grad is not None

        opt.zero_grad()
        assert w.grad is None

    def test_multiple_params(self, tolerance):
        """Should handle multiple parameter tensors."""
        w1 = torch.tensor([1.0], requires_grad=True)
        w2 = torch.tensor([2.0], requires_grad=True)
        opt = SGDWithMomentum([w1, w2], lr=0.1, momentum=0.0)

        loss = w1.sum() + w2.sum()
        loss.backward()
        opt.step()

        # grad for both is 1.0, so: param = param - 0.1 * 1.0
        assert torch.allclose(w1.data, torch.tensor([0.9]), **tolerance)
        assert torch.allclose(w2.data, torch.tensor([1.9]), **tolerance)

    def test_no_grad_param_skipped(self):
        """Parameters without gradients should be skipped."""
        w1 = torch.tensor([1.0], requires_grad=True)
        w2 = torch.tensor([2.0], requires_grad=True)
        opt = SGDWithMomentum([w1, w2], lr=0.1)

        # Only compute gradient for w1
        loss = w1.sum()
        loss.backward()
        opt.step()

        # w2 should be unchanged
        assert w2.data.item() == 2.0


# ============================================================================
# AdamW Tests
# ============================================================================


class TestAdamW:
    """Tests for AdamW optimizer."""

    def test_basic_step_reduces_loss(self):
        """AdamW should reduce the loss on a simple quadratic."""
        w = torch.tensor([5.0, -3.0], requires_grad=True)
        opt = AdamW([w], lr=0.1, weight_decay=0.0)

        initial_loss = (w ** 2).sum().item()

        for _ in range(50):
            opt.zero_grad()
            loss = (w ** 2).sum()
            loss.backward()
            opt.step()

        final_loss = (w ** 2).sum().item()
        assert final_loss < initial_loss * 0.1, (
            f"Expected loss to decrease significantly: {initial_loss} -> {final_loss}"
        )

    def test_matches_torch_adamw(self):
        """Custom AdamW should closely match torch.optim.AdamW on a quadratic.

        We run both optimizers on the same problem with the same hyperparameters
        and check that the parameter trajectories are nearly identical.
        """
        torch.manual_seed(123)

        lr = 1e-2
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 0.01
        num_steps = 20

        # Create two copies of the same parameters
        w_custom = torch.tensor([3.0, -2.0, 1.5], requires_grad=True)
        w_torch = torch.tensor([3.0, -2.0, 1.5], requires_grad=True)

        opt_custom = AdamW(
            [w_custom], lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )
        opt_torch = torch.optim.AdamW(
            [w_torch], lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )

        for step in range(num_steps):
            # Custom
            opt_custom.zero_grad()
            loss_custom = (w_custom ** 2).sum() + 0.5 * (w_custom * torch.tensor([1.0, 2.0, 3.0])).sum()
            loss_custom.backward()
            opt_custom.step()

            # Torch reference
            opt_torch.zero_grad()
            loss_torch = (w_torch ** 2).sum() + 0.5 * (w_torch * torch.tensor([1.0, 2.0, 3.0])).sum()
            loss_torch.backward()
            opt_torch.step()

            # Check parameters match after each step
            assert torch.allclose(w_custom.data, w_torch.data, atol=1e-5, rtol=1e-4), (
                f"Step {step}: custom={w_custom.data.tolist()}, "
                f"torch={w_torch.data.tolist()}"
            )

    def test_weight_decay_decoupled(self, tolerance):
        """Weight decay should be decoupled (applied to params, not gradients).

        With zero gradient, only weight decay should affect the parameters.
        The update should be: param -= lr * weight_decay * param
        """
        w = torch.tensor([1.0, 2.0], requires_grad=True)
        opt = AdamW([w], lr=0.1, weight_decay=0.1)

        # Create a zero gradient
        loss = (w * 0).sum()
        loss.backward()

        w_before = w.data.clone()
        opt.step()

        # With zero gradient, only weight decay acts:
        # param = param - lr * weight_decay * param = param * (1 - lr * weight_decay)
        expected = w_before * (1 - 0.1 * 0.1)
        assert torch.allclose(w.data, expected, **tolerance), (
            f"Expected {expected.tolist()}, got {w.data.tolist()}. "
            "Weight decay may not be decoupled correctly."
        )

    def test_zero_grad(self):
        """zero_grad should clear all gradients."""
        w = torch.tensor([1.0], requires_grad=True)
        opt = AdamW([w])

        loss = w.sum()
        loss.backward()
        assert w.grad is not None

        opt.zero_grad()
        assert w.grad is None

    def test_bias_correction(self, tolerance):
        """Bias correction should make early steps more aggressive.

        Without bias correction, early updates would be too small because
        moment estimates are biased toward zero.
        """
        w = torch.tensor([5.0], requires_grad=True)
        opt = AdamW([w], lr=0.01, betas=(0.9, 0.999), weight_decay=0.0)

        loss = (w ** 2).sum()
        loss.backward()
        opt.step()

        # After one step, with bias correction:
        # m1 = 0.1 * 10.0 = 1.0, m_hat = 1.0 / (1 - 0.9) = 10.0
        # v1 = 0.001 * 100.0 = 0.1, v_hat = 0.1 / (1 - 0.999) = 100.0
        # update = 0.01 * 10.0 / (sqrt(100.0) + 1e-8) = 0.01 * 10 / 10 = 0.01
        # w = 5.0 - 0.01 = 4.99
        expected = torch.tensor([4.99])
        assert torch.allclose(w.data, expected, atol=1e-4), (
            f"Expected ~{expected.item()}, got {w.data.item()}. "
            "Bias correction may be incorrect."
        )

    def test_multiple_params(self):
        """Should handle multiple parameter tensors."""
        w1 = torch.tensor([3.0], requires_grad=True)
        w2 = torch.tensor([-2.0, 1.0], requires_grad=True)
        opt = AdamW([w1, w2], lr=0.01, weight_decay=0.0)

        for _ in range(5):
            opt.zero_grad()
            loss = (w1 ** 2).sum() + (w2 ** 2).sum()
            loss.backward()
            opt.step()

        # Both should move toward zero
        assert w1.data.abs().item() < 3.0
        assert (w2.data.abs() < torch.tensor([2.0, 1.0])).all()


# ============================================================================
# Cosine LR Schedule Tests
# ============================================================================


class TestCosineLRSchedule:
    """Tests for cosine learning rate schedule with linear warmup."""

    def test_warmup_start(self):
        """LR at step 0 should be 0 (or near 0)."""
        lr = cosine_lr_schedule(
            step=0, total_steps=1000, warmup_steps=100, max_lr=1e-3
        )
        assert abs(lr) < 1e-8, f"LR at step 0 should be ~0, got {lr}"

    def test_warmup_end(self):
        """LR at the end of warmup should equal max_lr."""
        lr = cosine_lr_schedule(
            step=100, total_steps=1000, warmup_steps=100, max_lr=1e-3
        )
        assert abs(lr - 1e-3) < 1e-8, (
            f"LR at warmup end should be max_lr=1e-3, got {lr}"
        )

    def test_warmup_midpoint(self):
        """LR at warmup midpoint should be half of max_lr."""
        lr = cosine_lr_schedule(
            step=50, total_steps=1000, warmup_steps=100, max_lr=1e-3
        )
        assert abs(lr - 0.5e-3) < 1e-8, (
            f"LR at warmup midpoint should be 0.5e-3, got {lr}"
        )

    def test_warmup_is_linear(self):
        """Warmup should be linear: LR proportional to step."""
        max_lr = 1e-3
        warmup_steps = 100
        for step in [10, 25, 50, 75]:
            lr = cosine_lr_schedule(
                step=step, total_steps=1000, warmup_steps=warmup_steps,
                max_lr=max_lr,
            )
            expected = max_lr * step / warmup_steps
            assert abs(lr - expected) < 1e-8, (
                f"Step {step}: expected {expected}, got {lr}"
            )

    def test_end_of_training(self):
        """LR at the final step should equal min_lr."""
        lr = cosine_lr_schedule(
            step=1000, total_steps=1000, warmup_steps=100,
            max_lr=1e-3, min_lr=1e-4,
        )
        assert abs(lr - 1e-4) < 1e-6, (
            f"LR at end should be min_lr=1e-4, got {lr}"
        )

    def test_cosine_midpoint(self):
        """At the midpoint of cosine decay, LR should be halfway between max and min."""
        total_steps = 1000
        warmup_steps = 0
        max_lr = 1e-3
        min_lr = 1e-4
        midpoint = total_steps // 2

        lr = cosine_lr_schedule(
            step=midpoint, total_steps=total_steps, warmup_steps=warmup_steps,
            max_lr=max_lr, min_lr=min_lr,
        )
        expected_mid = (max_lr + min_lr) / 2
        assert abs(lr - expected_mid) < 1e-6, (
            f"Cosine midpoint should be {expected_mid}, got {lr}"
        )

    def test_monotonic_decay_after_warmup(self):
        """LR should monotonically decrease after warmup."""
        total_steps = 1000
        warmup_steps = 100
        max_lr = 1e-3

        lrs = [
            cosine_lr_schedule(
                step=s, total_steps=total_steps, warmup_steps=warmup_steps,
                max_lr=max_lr,
            )
            for s in range(warmup_steps, total_steps + 1)
        ]

        for i in range(1, len(lrs)):
            assert lrs[i] <= lrs[i - 1] + 1e-10, (
                f"LR should be monotonically decreasing after warmup, "
                f"but lr[{warmup_steps + i}]={lrs[i]} > lr[{warmup_steps + i - 1}]={lrs[i - 1]}"
            )

    def test_min_lr_zero(self):
        """Default min_lr=0 should bring LR to 0 at the end."""
        lr = cosine_lr_schedule(
            step=1000, total_steps=1000, warmup_steps=100,
            max_lr=1e-3, min_lr=0.0,
        )
        assert abs(lr) < 1e-8, f"LR at end with min_lr=0 should be ~0, got {lr}"

    def test_returns_float(self):
        """Should return a Python float, not a tensor."""
        lr = cosine_lr_schedule(
            step=50, total_steps=1000, warmup_steps=100, max_lr=1e-3
        )
        assert isinstance(lr, float), f"Expected float, got {type(lr)}"
