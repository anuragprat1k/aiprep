"""
Tests for NumPy Exercise 08: Loss Functions

Self-contained: no torch anywhere. Where the original suite used
F.cross_entropy / autograd as the reference, we substitute an inline
pure-NumPy reference and/or a central finite-difference check.

The manual gradient returned by `cross_entropy_loss(..., return_grad=True)`
is verified against a central finite difference of the scalar forward loss:
    grad_num[i] ~= (L(x + eps e_i) - L(x - eps e_i)) / (2 eps)
Autograd-flow tests (no manual-grad counterpart) become finite-difference
input-sensitivity checks.
"""

import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests_np.conftest import _import_exercise_np

_mod = _import_exercise_np("08_loss_functions")
cross_entropy_loss = _mod.cross_entropy_loss
cross_entropy_with_label_smoothing = _mod.cross_entropy_with_label_smoothing
kl_divergence = _mod.kl_divergence
focal_loss = _mod.focal_loss


# ============================================================================
# Pure-NumPy reference helpers (replace torch.nn.functional references)
# ============================================================================


def _log_softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    s = x - m
    return s - np.log(np.sum(np.exp(s), axis=axis, keepdims=True))


def _ref_cross_entropy(logits_2d, targets_1d, ignore_index=-100):
    """Reference: F.cross_entropy(logits_2d, targets_1d) equivalent."""
    log_sm = _log_softmax(logits_2d, axis=-1)
    mask = targets_1d != ignore_index
    safe = np.where(mask, targets_1d, 0)
    rows = np.arange(logits_2d.shape[0])
    nll = -log_sm[rows, safe]
    num_valid = max(int(mask.sum()), 1)
    return (nll * mask).sum() / num_valid


def _scalar(loss):
    """cross_entropy_loss returns a float when return_grad is False."""
    if isinstance(loss, tuple):
        return loss[0]
    return float(loss)


def _finite_diff_grad(fn, x, eps=1e-5):
    """Central finite-difference gradient of scalar fn(x) wrt every entry."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        lp = fn(x)
        x[idx] = orig - eps
        lm = fn(x)
        x[idx] = orig
        grad[idx] = (lp - lm) / (2.0 * eps)
        it.iternext()
    return grad


def _finite_and_sensitive(fn, x):
    """Output is finite and a perturbation changes it (autograd-flow proxy)."""
    y0 = fn(x)
    assert np.all(np.isfinite(y0))
    xp = x.copy()
    xp.flat[0] += 1.0  # large bump: scalar loss over many entries is averaged
    y1 = fn(xp)
    assert np.all(np.isfinite(y1))
    assert not np.allclose(y0, y1, atol=1e-9, rtol=0), (
        "output insensitive to input — broken forward"
    )


# ============================================================================
# Cross-Entropy Loss Tests
# ============================================================================


class TestCrossEntropyLoss:
    """Tests for manual cross-entropy loss."""

    def test_matches_reference(self, tolerance):
        """Should match the inline NumPy cross-entropy reference."""
        batch, seq_len, vocab_size = 4, 16, 100
        logits = np.random.randn(batch, seq_len, vocab_size)
        targets = np.random.randint(0, vocab_size, (batch, seq_len))

        our_loss = _scalar(cross_entropy_loss(logits, targets))
        ref_loss = _ref_cross_entropy(
            logits.reshape(-1, vocab_size), targets.reshape(-1)
        )
        assert np.allclose(our_loss, ref_loss, **tolerance), (
            f"Our loss {our_loss:.6f} != reference {ref_loss:.6f}"
        )

    def test_matches_reference_various_shapes(self, tolerance):
        """Should match reference for different batch/seq/vocab sizes."""
        for batch, seq_len, vocab_size in [(1, 1, 10), (2, 8, 50), (8, 32, 500)]:
            logits = np.random.randn(batch, seq_len, vocab_size)
            targets = np.random.randint(0, vocab_size, (batch, seq_len))
            our_loss = _scalar(cross_entropy_loss(logits, targets))
            ref_loss = _ref_cross_entropy(
                logits.reshape(-1, vocab_size), targets.reshape(-1)
            )
            assert np.allclose(our_loss, ref_loss, **tolerance)

    def test_ignore_index(self, tolerance):
        """Positions with ignore_index should not contribute to loss."""
        batch, seq_len, vocab_size = 2, 10, 50
        logits = np.random.randn(batch, seq_len, vocab_size)
        targets = np.random.randint(0, vocab_size, (batch, seq_len))
        targets[0, 5:] = -100
        targets[1, 8:] = -100

        our_loss = _scalar(cross_entropy_loss(logits, targets, ignore_index=-100))
        ref_loss = _ref_cross_entropy(
            logits.reshape(-1, vocab_size), targets.reshape(-1), ignore_index=-100
        )
        assert np.allclose(our_loss, ref_loss, **tolerance)

    def test_all_ignored(self):
        """Should not produce NaN/Inf when all positions are ignored."""
        logits = np.random.randn(2, 5, 30)
        targets = np.full((2, 5), -100, dtype=np.int64)
        loss = _scalar(cross_entropy_loss(logits, targets))
        assert not np.isnan(loss)
        assert not np.isinf(loss)

    def test_numerical_stability_large_logits(self, tolerance):
        """Should handle very large logit values without overflow."""
        logits = np.random.randn(2, 5, 30) * 100
        targets = np.random.randint(0, 30, (2, 5))

        our_loss = _scalar(cross_entropy_loss(logits, targets))
        ref_loss = _ref_cross_entropy(logits.reshape(-1, 30), targets.reshape(-1))
        assert not np.isnan(our_loss), "Loss is NaN with large logits"
        assert not np.isinf(our_loss), "Loss is Inf with large logits"
        assert np.allclose(our_loss, ref_loss, **tolerance)

    def test_scalar_output(self):
        """Loss should be a scalar."""
        logits = np.random.randn(2, 5, 30)
        targets = np.random.randint(0, 30, (2, 5))
        loss = _scalar(cross_entropy_loss(logits, targets))
        assert np.ndim(loss) == 0

    def test_loss_positive(self):
        """Cross-entropy loss should always be non-negative."""
        logits = np.random.randn(4, 10, 50)
        targets = np.random.randint(0, 50, (4, 10))
        loss = _scalar(cross_entropy_loss(logits, targets))
        assert loss >= 0

    def test_perfect_prediction_low_loss(self):
        """Loss should be very low when logits strongly predict the target."""
        vocab_size = 10
        logits = np.full((1, 1, vocab_size), -10.0)
        targets = np.array([[3]])
        logits[0, 0, 3] = 100.0
        loss = _scalar(cross_entropy_loss(logits, targets))
        assert loss < 0.01

    def test_manual_gradient_matches_finite_difference(self):
        """The returned analytic dL/dlogits matches a central finite diff."""
        batch, seq_len, vocab_size = 2, 4, 12
        logits = np.random.randn(batch, seq_len, vocab_size)
        targets = np.random.randint(0, vocab_size, (batch, seq_len))

        loss, grad = cross_entropy_loss(logits, targets, return_grad=True)
        assert grad.shape == logits.shape

        grad_num = _finite_diff_grad(
            lambda z: _scalar(cross_entropy_loss(z, targets)), logits.copy()
        )
        assert np.allclose(grad, grad_num, atol=1e-4, rtol=1e-3), (
            f"max abs diff = {np.max(np.abs(grad - grad_num)):.3e}"
        )

    def test_manual_gradient_respects_ignore_index(self):
        """Gradient is zero at ignored positions and matches finite diff."""
        batch, seq_len, vocab_size = 2, 5, 15
        logits = np.random.randn(batch, seq_len, vocab_size)
        targets = np.random.randint(0, vocab_size, (batch, seq_len))
        targets[0, 3:] = -100

        loss, grad = cross_entropy_loss(
            logits, targets, ignore_index=-100, return_grad=True
        )
        assert np.allclose(grad[0, 3:], 0.0), "grad must be 0 at ignored positions"

        grad_num = _finite_diff_grad(
            lambda z: _scalar(cross_entropy_loss(z, targets, ignore_index=-100)),
            logits.copy(),
        )
        assert np.allclose(grad, grad_num, atol=1e-4, rtol=1e-3)


# ============================================================================
# Label Smoothing Tests
# ============================================================================


class TestLabelSmoothing:
    """Tests for cross-entropy with label smoothing."""

    def test_smoothing_zero_matches_ce(self, tolerance):
        """With smoothing=0, should match standard cross-entropy."""
        logits = np.random.randn(4, 10, 50)
        targets = np.random.randint(0, 50, (4, 10))

        smoothed = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.0)
        standard = _ref_cross_entropy(logits.reshape(-1, 50), targets.reshape(-1))
        assert np.allclose(smoothed, standard, **tolerance)

    def test_smoothing_increases_loss(self):
        """Label smoothing should increase loss when model is confident."""
        vocab_size = 10
        logits = np.zeros((2, 5, vocab_size))
        targets = np.random.randint(0, vocab_size, (2, 5))
        for b in range(2):
            for s in range(5):
                logits[b, s, targets[b, s]] = 5.0

        standard = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.0)
        smoothed = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.1)
        assert smoothed > standard

    def test_smoothing_reduces_confidence(self):
        """Label smoothing penalizes overconfident predictions more than CE."""
        vocab_size = 10
        logits = np.zeros((1, 1, vocab_size))
        logits[0, 0, 0] = 100.0
        targets = np.array([[0]])

        standard = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.0)
        smoothed = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.1)
        assert smoothed > standard

    def test_ignore_index(self):
        """Should respect ignore_index with label smoothing."""
        logits = np.random.randn(2, 10, 50)
        targets = np.random.randint(0, 50, (2, 10))
        targets[0, 5:] = -100

        loss = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.1)
        assert not np.isnan(loss)
        assert not np.isinf(loss)
        assert loss > 0

    def test_smoothing_distribution_sums_to_one(self):
        """The smoothed target distribution should sum to 1."""
        smoothing = 0.1
        num_classes = 50
        one_hot = np.zeros(num_classes)
        one_hot[7] = 1.0
        target_dist = (1 - smoothing) * one_hot + smoothing / num_classes
        assert np.allclose(target_dist.sum(), 1.0, atol=1e-6)

    def test_input_sensitivity(self):
        """Loss must be finite and sensitive to input (autograd-flow proxy)."""
        logits = np.random.randn(2, 5, 30)
        targets = np.random.randint(0, 30, (2, 5))
        _finite_and_sensitive(
            lambda z: cross_entropy_with_label_smoothing(z, targets, smoothing=0.1),
            logits,
        )


# ============================================================================
# KL Divergence Tests
# ============================================================================


class TestKLDivergence:
    """Tests for KL divergence from logits."""

    def test_identical_distributions_zero(self):
        """KL divergence should be 0 when P == Q."""
        logits = np.random.randn(4, 10, 50)
        kl = kl_divergence(logits, logits)
        assert np.allclose(kl, 0.0, atol=1e-5), (
            f"KL should be 0 for identical distributions, got {kl}"
        )

    def test_non_negative(self):
        """KL divergence should always be >= 0 (Gibbs' inequality)."""
        p_logits = np.random.randn(4, 10, 50)
        q_logits = np.random.randn(4, 10, 50)
        kl = kl_divergence(p_logits, q_logits)
        assert kl >= -1e-5, f"KL should be non-negative, got {kl}"

    def test_asymmetric(self):
        """KL(P||Q) should generally differ from KL(Q||P)."""
        p_logits = np.random.randn(4, 10, 50)
        q_logits = np.random.randn(4, 10, 50)
        kl_pq = kl_divergence(p_logits, q_logits)
        kl_qp = kl_divergence(q_logits, p_logits)
        assert not np.allclose(kl_pq, kl_qp, atol=1e-3), "KL should be asymmetric"

    def test_matches_reference(self, tolerance):
        """Should match the inline NumPy KL reference."""
        p_logits = np.random.randn(4, 10, 50)
        q_logits = np.random.randn(4, 10, 50)

        our_kl = kl_divergence(p_logits, q_logits)
        log_p = _log_softmax(p_logits, axis=-1)
        log_q = _log_softmax(q_logits, axis=-1)
        p = np.exp(log_p)
        ref_kl = (p * (log_p - log_q)).sum(axis=-1).mean()
        assert np.allclose(our_kl, ref_kl, **tolerance)

    def test_scalar_output(self):
        """KL divergence should be a scalar."""
        p_logits = np.random.randn(2, 5, 30)
        q_logits = np.random.randn(2, 5, 30)
        kl = kl_divergence(p_logits, q_logits)
        assert np.ndim(kl) == 0

    def test_different_shapes(self):
        """Should work with various input shapes."""
        for shape in [(2, 10), (4, 8, 20), (1, 1, 5)]:
            p = np.random.randn(*shape)
            q = np.random.randn(*shape)
            kl = kl_divergence(p, q)
            assert np.ndim(kl) == 0
            assert kl >= -1e-5


# ============================================================================
# Focal Loss Tests
# ============================================================================


class TestFocalLoss:
    """Tests for focal loss."""

    def test_gamma_zero_matches_ce(self, tolerance):
        """With gamma=0, focal loss should match standard cross-entropy."""
        logits = np.random.randn(4, 10, 50)
        targets = np.random.randint(0, 50, (4, 10))

        fl = focal_loss(logits, targets, gamma=0.0)
        ce = _ref_cross_entropy(logits.reshape(-1, 50), targets.reshape(-1))
        assert np.allclose(fl, ce, **tolerance), (
            f"Focal loss (gamma=0) {fl:.6f} != CE {ce:.6f}"
        )

    def test_focal_less_than_ce(self):
        """Focal loss (gamma>0) should generally be <= CE."""
        logits = np.random.randn(4, 10, 50)
        targets = np.random.randint(0, 50, (4, 10))
        fl = focal_loss(logits, targets, gamma=2.0)
        ce = _ref_cross_entropy(logits.reshape(-1, 50), targets.reshape(-1))
        assert fl <= ce + 1e-5, f"Focal loss {fl:.6f} should be <= CE {ce:.6f}"

    def test_higher_gamma_lower_loss(self):
        """Higher gamma should produce lower loss."""
        logits = np.random.randn(4, 10, 50)
        targets = np.random.randint(0, 50, (4, 10))
        fl_1 = focal_loss(logits, targets, gamma=1.0)
        fl_2 = focal_loss(logits, targets, gamma=2.0)
        fl_5 = focal_loss(logits, targets, gamma=5.0)
        assert fl_5 <= fl_2 + 1e-5
        assert fl_2 <= fl_1 + 1e-5

    def test_ignore_index(self):
        """Should respect ignore_index."""
        logits = np.random.randn(2, 10, 50)
        targets = np.random.randint(0, 50, (2, 10))
        targets[0, 5:] = -100
        loss = focal_loss(logits, targets, gamma=2.0)
        assert not np.isnan(loss)
        assert not np.isinf(loss)
        assert loss > 0

    def test_scalar_output(self):
        """Focal loss should be a scalar."""
        logits = np.random.randn(2, 5, 30)
        targets = np.random.randint(0, 30, (2, 5))
        loss = focal_loss(logits, targets)
        assert np.ndim(loss) == 0

    def test_loss_non_negative(self):
        """Focal loss should be non-negative."""
        logits = np.random.randn(4, 10, 50)
        targets = np.random.randint(0, 50, (4, 10))
        loss = focal_loss(logits, targets, gamma=2.0)
        assert loss >= 0

    def test_input_sensitivity(self):
        """Loss must be finite and sensitive to input (autograd-flow proxy)."""
        logits = np.random.randn(2, 5, 30)
        targets = np.random.randint(0, 30, (2, 5))
        _finite_and_sensitive(
            lambda z: focal_loss(z, targets, gamma=2.0), logits
        )

    def test_hard_examples_weighted_more(self):
        """Focal loss should weight hard examples more than easy ones."""
        vocab_size = 10
        easy_logits = np.full((1, 1, vocab_size), -10.0)
        easy_logits[0, 0, 3] = 10.0
        easy_targets = np.array([[3]])

        hard_logits = np.zeros((1, 1, vocab_size))
        hard_targets = np.array([[3]])

        easy_fl = focal_loss(easy_logits, easy_targets, gamma=2.0)
        hard_fl = focal_loss(hard_logits, hard_targets, gamma=2.0)
        easy_ce = _ref_cross_entropy(
            easy_logits.reshape(-1, vocab_size), easy_targets.reshape(-1)
        )
        hard_ce = _ref_cross_entropy(
            hard_logits.reshape(-1, vocab_size), hard_targets.reshape(-1)
        )
        easy_ratio = easy_fl / max(easy_ce, 1e-10)
        hard_ratio = hard_fl / max(hard_ce, 1e-10)
        assert easy_ratio < hard_ratio, (
            "Focal loss should reduce easy examples more than hard examples"
        )
