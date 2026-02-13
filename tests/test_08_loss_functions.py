"""
Tests for Exercise 08: Loss Functions

Tests verify custom loss implementations against PyTorch reference
implementations and mathematical properties.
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

_mod = _import_exercise("08_loss_functions")
cross_entropy_loss = _mod.cross_entropy_loss
cross_entropy_with_label_smoothing = _mod.cross_entropy_with_label_smoothing
kl_divergence = _mod.kl_divergence
focal_loss = _mod.focal_loss


# ============================================================================
# Cross-Entropy Loss Tests
# ============================================================================


class TestCrossEntropyLoss:
    """Tests for manual cross-entropy loss."""

    def test_matches_pytorch(self, tolerance):
        """Should match torch.nn.functional.cross_entropy."""
        batch, seq_len, vocab_size = 4, 16, 100
        logits = torch.randn(batch, seq_len, vocab_size)
        targets = torch.randint(0, vocab_size, (batch, seq_len))

        our_loss = cross_entropy_loss(logits, targets)
        ref_loss = F.cross_entropy(
            logits.reshape(-1, vocab_size), targets.reshape(-1)
        )

        assert torch.allclose(our_loss, ref_loss, **tolerance), (
            f"Our loss {our_loss.item():.6f} != PyTorch {ref_loss.item():.6f}"
        )

    def test_matches_pytorch_various_shapes(self, tolerance):
        """Should match PyTorch for different batch/seq/vocab sizes."""
        for batch, seq_len, vocab_size in [(1, 1, 10), (2, 8, 50), (8, 32, 500)]:
            logits = torch.randn(batch, seq_len, vocab_size)
            targets = torch.randint(0, vocab_size, (batch, seq_len))

            our_loss = cross_entropy_loss(logits, targets)
            ref_loss = F.cross_entropy(
                logits.reshape(-1, vocab_size), targets.reshape(-1)
            )
            assert torch.allclose(our_loss, ref_loss, **tolerance)

    def test_ignore_index(self, tolerance):
        """Positions with ignore_index should not contribute to loss."""
        batch, seq_len, vocab_size = 2, 10, 50
        logits = torch.randn(batch, seq_len, vocab_size)
        targets = torch.randint(0, vocab_size, (batch, seq_len))

        # Set some positions to ignore
        targets[0, 5:] = -100
        targets[1, 8:] = -100

        our_loss = cross_entropy_loss(logits, targets, ignore_index=-100)
        ref_loss = F.cross_entropy(
            logits.reshape(-1, vocab_size), targets.reshape(-1), ignore_index=-100
        )

        assert torch.allclose(our_loss, ref_loss, **tolerance)

    def test_all_ignored(self):
        """Should not produce NaN/Inf when all positions are ignored."""
        logits = torch.randn(2, 5, 30)
        targets = torch.full((2, 5), -100, dtype=torch.long)

        loss = cross_entropy_loss(logits, targets)
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_numerical_stability_large_logits(self, tolerance):
        """Should handle very large logit values without overflow."""
        logits = torch.randn(2, 5, 30) * 100  # Large logits
        targets = torch.randint(0, 30, (2, 5))

        our_loss = cross_entropy_loss(logits, targets)
        ref_loss = F.cross_entropy(
            logits.reshape(-1, 30), targets.reshape(-1)
        )

        assert not torch.isnan(our_loss), "Loss is NaN with large logits"
        assert not torch.isinf(our_loss), "Loss is Inf with large logits"
        assert torch.allclose(our_loss, ref_loss, **tolerance)

    def test_scalar_output(self):
        """Loss should be a scalar tensor."""
        logits = torch.randn(2, 5, 30)
        targets = torch.randint(0, 30, (2, 5))
        loss = cross_entropy_loss(logits, targets)
        assert loss.dim() == 0, "Loss should be a scalar (0-dimensional tensor)"

    def test_loss_positive(self):
        """Cross-entropy loss should always be non-negative."""
        logits = torch.randn(4, 10, 50)
        targets = torch.randint(0, 50, (4, 10))
        loss = cross_entropy_loss(logits, targets)
        assert loss.item() >= 0

    def test_perfect_prediction_low_loss(self):
        """Loss should be very low when logits strongly predict the target."""
        vocab_size = 10
        logits = torch.full((1, 1, vocab_size), -10.0)
        targets = torch.tensor([[3]])
        logits[0, 0, 3] = 100.0  # Strongly predict class 3

        loss = cross_entropy_loss(logits, targets)
        assert loss.item() < 0.01

    def test_gradients_flow(self):
        """Gradients should flow back through the loss."""
        logits = torch.randn(2, 5, 30, requires_grad=True)
        targets = torch.randint(0, 30, (2, 5))
        loss = cross_entropy_loss(logits, targets)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.shape == logits.shape


# ============================================================================
# Label Smoothing Tests
# ============================================================================


class TestLabelSmoothing:
    """Tests for cross-entropy with label smoothing."""

    def test_smoothing_zero_matches_ce(self, tolerance):
        """With smoothing=0, should match standard cross-entropy."""
        logits = torch.randn(4, 10, 50)
        targets = torch.randint(0, 50, (4, 10))

        smoothed = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.0)
        standard = F.cross_entropy(
            logits.reshape(-1, 50), targets.reshape(-1)
        )

        assert torch.allclose(smoothed, standard, **tolerance)

    def test_smoothing_increases_loss(self):
        """Label smoothing should increase loss when model is confident.

        For a well-trained model (confident predictions), label smoothing
        adds a penalty because the model cannot reach zero loss.
        """
        vocab_size = 10
        # Create logits where model is fairly confident (not random)
        logits = torch.zeros(2, 5, vocab_size)
        targets = torch.randint(0, vocab_size, (2, 5))
        for b in range(2):
            for s in range(5):
                logits[b, s, targets[b, s]] = 5.0  # Confident predictions

        standard = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.0)
        smoothed = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.1)

        # Smoothed loss should be strictly higher for confident predictions
        assert smoothed.item() > standard.item()

    def test_smoothing_reduces_confidence(self):
        """Label smoothing should penalize overconfident predictions less than CE."""
        vocab_size = 10
        # Model is very confident about class 0
        logits = torch.zeros(1, 1, vocab_size)
        logits[0, 0, 0] = 100.0
        targets = torch.tensor([[0]])

        standard = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.0)
        smoothed = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.1)

        # Smoothed loss should be higher because it assigns some probability to all classes
        assert smoothed.item() > standard.item()

    def test_ignore_index(self, tolerance):
        """Should respect ignore_index with label smoothing."""
        logits = torch.randn(2, 10, 50)
        targets = torch.randint(0, 50, (2, 10))
        targets[0, 5:] = -100

        loss = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.1)
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
        assert loss.item() > 0

    def test_smoothing_distribution_sums_to_one(self):
        """The smoothed target distribution should sum to 1.

        target_dist = (1 - smoothing) * one_hot + smoothing / num_classes
        Sum = (1 - smoothing) * 1 + smoothing / num_classes * num_classes
            = (1 - smoothing) + smoothing = 1
        """
        smoothing = 0.1
        num_classes = 50
        one_hot = torch.zeros(num_classes)
        one_hot[7] = 1.0
        target_dist = (1 - smoothing) * one_hot + smoothing / num_classes
        assert torch.allclose(target_dist.sum(), torch.tensor(1.0), atol=1e-6)

    def test_gradients_flow(self):
        """Gradients should flow back through label-smoothed loss."""
        logits = torch.randn(2, 5, 30, requires_grad=True)
        targets = torch.randint(0, 30, (2, 5))
        loss = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.1)
        loss.backward()
        assert logits.grad is not None


# ============================================================================
# KL Divergence Tests
# ============================================================================


class TestKLDivergence:
    """Tests for KL divergence from logits."""

    def test_identical_distributions_zero(self):
        """KL divergence should be 0 when P == Q."""
        logits = torch.randn(4, 10, 50)
        kl = kl_divergence(logits, logits)
        assert torch.allclose(kl, torch.tensor(0.0), atol=1e-5), (
            f"KL divergence should be 0 for identical distributions, got {kl.item()}"
        )

    def test_non_negative(self):
        """KL divergence should always be >= 0 (Gibbs' inequality)."""
        p_logits = torch.randn(4, 10, 50)
        q_logits = torch.randn(4, 10, 50)
        kl = kl_divergence(p_logits, q_logits)
        assert kl.item() >= -1e-5, f"KL divergence should be non-negative, got {kl.item()}"

    def test_asymmetric(self):
        """KL(P||Q) should generally differ from KL(Q||P)."""
        p_logits = torch.randn(4, 10, 50)
        q_logits = torch.randn(4, 10, 50)

        kl_pq = kl_divergence(p_logits, q_logits)
        kl_qp = kl_divergence(q_logits, p_logits)

        # They should not be exactly equal (with high probability for random logits)
        assert not torch.allclose(kl_pq, kl_qp, atol=1e-3), (
            "KL divergence should be asymmetric"
        )

    def test_matches_pytorch(self, tolerance):
        """Should match PyTorch's KL divergence computation."""
        p_logits = torch.randn(4, 10, 50)
        q_logits = torch.randn(4, 10, 50)

        our_kl = kl_divergence(p_logits, q_logits)

        # PyTorch reference
        log_p = F.log_softmax(p_logits, dim=-1)
        log_q = F.log_softmax(q_logits, dim=-1)
        ref_kl = F.kl_div(log_q, log_p, log_target=True, reduction="batchmean")
        # F.kl_div with batchmean divides by the first dimension (batch size)
        # We need to account for the different reduction
        # Our implementation averages over all positions
        p = F.softmax(p_logits, dim=-1)
        ref_kl_manual = (p * (log_p - log_q)).sum(dim=-1).mean()

        assert torch.allclose(our_kl, ref_kl_manual, **tolerance)

    def test_scalar_output(self):
        """KL divergence should be a scalar."""
        p_logits = torch.randn(2, 5, 30)
        q_logits = torch.randn(2, 5, 30)
        kl = kl_divergence(p_logits, q_logits)
        assert kl.dim() == 0

    def test_gradients_flow(self):
        """Gradients should flow back through KL divergence."""
        p_logits = torch.randn(2, 5, 30, requires_grad=True)
        q_logits = torch.randn(2, 5, 30, requires_grad=True)
        kl = kl_divergence(p_logits, q_logits)
        kl.backward()
        assert p_logits.grad is not None
        assert q_logits.grad is not None

    def test_different_shapes(self):
        """Should work with various input shapes."""
        for shape in [(2, 10), (4, 8, 20), (1, 1, 5)]:
            p = torch.randn(*shape)
            q = torch.randn(*shape)
            kl = kl_divergence(p, q)
            assert kl.dim() == 0
            assert kl.item() >= -1e-5


# ============================================================================
# Focal Loss Tests
# ============================================================================


class TestFocalLoss:
    """Tests for focal loss."""

    def test_gamma_zero_matches_ce(self, tolerance):
        """With gamma=0, focal loss should match standard cross-entropy."""
        logits = torch.randn(4, 10, 50)
        targets = torch.randint(0, 50, (4, 10))

        fl = focal_loss(logits, targets, gamma=0.0)
        ce = F.cross_entropy(
            logits.reshape(-1, 50), targets.reshape(-1)
        )

        assert torch.allclose(fl, ce, **tolerance), (
            f"Focal loss (gamma=0) {fl.item():.6f} != CE {ce.item():.6f}"
        )

    def test_focal_less_than_ce(self):
        """Focal loss (gamma>0) should generally be <= CE since it down-weights easy examples."""
        logits = torch.randn(4, 10, 50)
        targets = torch.randint(0, 50, (4, 10))

        fl = focal_loss(logits, targets, gamma=2.0)
        ce = F.cross_entropy(
            logits.reshape(-1, 50), targets.reshape(-1)
        )

        assert fl.item() <= ce.item() + 1e-5, (
            f"Focal loss {fl.item():.6f} should be <= CE {ce.item():.6f}"
        )

    def test_higher_gamma_lower_loss(self):
        """Higher gamma should produce lower loss by down-weighting easy examples more."""
        logits = torch.randn(4, 10, 50)
        targets = torch.randint(0, 50, (4, 10))

        fl_1 = focal_loss(logits, targets, gamma=1.0)
        fl_2 = focal_loss(logits, targets, gamma=2.0)
        fl_5 = focal_loss(logits, targets, gamma=5.0)

        assert fl_5.item() <= fl_2.item() + 1e-5
        assert fl_2.item() <= fl_1.item() + 1e-5

    def test_ignore_index(self):
        """Should respect ignore_index."""
        logits = torch.randn(2, 10, 50)
        targets = torch.randint(0, 50, (2, 10))
        targets[0, 5:] = -100

        loss = focal_loss(logits, targets, gamma=2.0)
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
        assert loss.item() > 0

    def test_scalar_output(self):
        """Focal loss should be a scalar."""
        logits = torch.randn(2, 5, 30)
        targets = torch.randint(0, 30, (2, 5))
        loss = focal_loss(logits, targets)
        assert loss.dim() == 0

    def test_loss_non_negative(self):
        """Focal loss should be non-negative."""
        logits = torch.randn(4, 10, 50)
        targets = torch.randint(0, 50, (4, 10))
        loss = focal_loss(logits, targets, gamma=2.0)
        assert loss.item() >= 0

    def test_gradients_flow(self):
        """Gradients should flow back through focal loss."""
        logits = torch.randn(2, 5, 30, requires_grad=True)
        targets = torch.randint(0, 30, (2, 5))
        loss = focal_loss(logits, targets, gamma=2.0)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.shape == logits.shape

    def test_hard_examples_weighted_more(self):
        """Focal loss should weight hard examples more than easy ones."""
        vocab_size = 10

        # Easy example: model is very confident and correct
        easy_logits = torch.full((1, 1, vocab_size), -10.0)
        easy_logits[0, 0, 3] = 10.0
        easy_targets = torch.tensor([[3]])

        # Hard example: model assigns roughly equal probability
        hard_logits = torch.zeros(1, 1, vocab_size)
        hard_targets = torch.tensor([[3]])

        easy_fl = focal_loss(easy_logits, easy_targets, gamma=2.0)
        hard_fl = focal_loss(hard_logits, hard_targets, gamma=2.0)

        easy_ce = F.cross_entropy(
            easy_logits.reshape(-1, vocab_size), easy_targets.reshape(-1)
        )
        hard_ce = F.cross_entropy(
            hard_logits.reshape(-1, vocab_size), hard_targets.reshape(-1)
        )

        # Focal loss reduces the easy example's contribution much more
        # than the hard example's contribution relative to CE
        easy_ratio = easy_fl.item() / max(easy_ce.item(), 1e-10)
        hard_ratio = hard_fl.item() / max(hard_ce.item(), 1e-10)
        assert easy_ratio < hard_ratio, (
            "Focal loss should reduce easy examples more than hard examples"
        )
