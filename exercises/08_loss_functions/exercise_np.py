"""
Exercise 08 (NumPy): Loss Functions
===================================

Pure-NumPy port of the loss-functions exercise. No torch, no autograd.

Understanding loss functions deeply is critical for:
- Debugging training (is the loss behaving as expected?)
- Implementing distillation (KL divergence)
- Handling class imbalance (focal loss)
- Improving generalization (label smoothing)

Numerical stability is paramount: naive log(softmax(x)) overflows/underflows.
The log-sum-exp trick is essential:
    log(sum(exp(x))) = max(x) + log(sum(exp(x - max(x))))

This is the exercise where MANUAL GRADIENTS matter. `cross_entropy_loss`
returns its analytic gradient dL/dlogits alongside the scalar loss so it can
be checked against a central finite difference of the forward loss.

Dependencies: numpy
"""

from typing import Optional

import numpy as np


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically-stable log-softmax along ``axis``.

    log_softmax(x)_i = x_i - max(x) - log(sum(exp(x - max(x))))

    Args:
        logits: array of any shape.
        axis: axis along which to normalize.

    Returns:
        Array of the same shape as ``logits``.
    """
    raise NotImplementedError("Implement log_softmax")


def cross_entropy_loss(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
    return_grad: bool = False,
):
    """Compute cross-entropy loss manually with numerical stability.

    Cross-entropy for classification: L = -log(p_target)
    where p_target = exp(logit_target) / sum(exp(logits)).

    Use the log-sum-exp trick (see ``log_softmax``) to avoid overflow.

    Steps:
        1. Reshape logits to (N, vocab_size) and targets to (N,)
           where N = batch * seq_len.
        2. Compute log_softmax along the last axis.
        3. Gather the log-prob of the correct class at each position.
        4. Mask positions where target == ignore_index.
        5. Average the loss over non-ignored positions only
           (divide by max(num_valid, 1) so all-ignored does not divide by 0).

    Manual gradient (when ``return_grad=True``):
        For the mean negative-log-likelihood over the V valid positions,
            dL/dlogits[n] = (softmax(logits[n]) - one_hot(target[n])) / V
        for valid n, and 0 for ignored positions. Returned reshaped to the
        original logits shape.

    Args:
        logits: (batch, seq_len, vocab_size) — raw model output.
        targets: (batch, seq_len) — integer class indices.
        ignore_index: target value to ignore (e.g. padding).
        return_grad: if True, also return dL/dlogits with the input shape.

    Returns:
        If return_grad is False: scalar float loss.
        If return_grad is True: (loss, grad) where grad has logits' shape.
    """
    raise NotImplementedError("Implement cross_entropy_loss")


def cross_entropy_with_label_smoothing(
    logits: np.ndarray,
    targets: np.ndarray,
    smoothing: float = 0.1,
    ignore_index: int = -100,
) -> float:
    """Cross-entropy loss with label smoothing.

    Instead of a one-hot target, use:
        target_dist = (1 - smoothing) * one_hot(target) + smoothing / num_classes

    The loss becomes:
        L = (1 - smoothing) * (-log_softmax[target])
            + smoothing * (-mean(log_softmax))

    Steps:
        1. Reshape logits to (N, vocab_size) and targets to (N,).
        2. Compute log_softmax along the last axis.
        3. hard part: -log_softmax at the target index.
        4. smooth part: -mean(log_softmax) over all classes.
        5. loss = (1 - smoothing) * hard + smoothing * smooth.
        6. Mask ignore_index positions and average over valid positions.

    Args:
        logits: (batch, seq_len, vocab_size)
        targets: (batch, seq_len)
        smoothing: label smoothing factor in [0, 1]. 0 = standard CE.
        ignore_index: target value to ignore.

    Returns:
        Scalar float: mean smoothed cross-entropy loss.
    """
    raise NotImplementedError("Implement cross_entropy_with_label_smoothing")


def kl_divergence(
    p_logits: np.ndarray,
    q_logits: np.ndarray,
) -> float:
    """Compute KL divergence KL(P || Q) from logits.

    KL(P || Q) = sum_x P(x) * (log P(x) - log Q(x))

    Not symmetric: KL(P||Q) != KL(Q||P). Critical for distillation
    (P = teacher, Q = student).

    Steps:
        1. Compute log_softmax of both p_logits and q_logits (last axis).
        2. P(x) = exp(log_softmax(p_logits)).
        3. KL = sum over classes of P(x) * (log P(x) - log Q(x)).
        4. Average over all positions (all axes except the last).

    Args:
        p_logits: logits for distribution P. Shape (..., num_classes).
        q_logits: logits for distribution Q. Shape (..., num_classes).

    Returns:
        Scalar float: mean KL divergence.
    """
    raise NotImplementedError("Implement kl_divergence")


def focal_loss(
    logits: np.ndarray,
    targets: np.ndarray,
    gamma: float = 2.0,
    ignore_index: int = -100,
) -> float:
    """Compute focal loss for handling class imbalance.

    FL(p_t) = -(1 - p_t)^gamma * log(p_t)

    where p_t is the predicted probability of the correct class.
    gamma=0 reduces to standard cross-entropy; gamma>0 down-weights
    easy (well-classified) examples.

    Steps:
        1. Reshape logits to (N, vocab_size) and targets to (N,).
        2. Compute log_softmax for numerical stability.
        3. Gather log(p_t) for the target class.
        4. p_t = exp(log(p_t)).
        5. focal weight = (1 - p_t)^gamma.
        6. loss = -focal_weight * log(p_t).
        7. Mask ignore_index positions and average over valid positions.

    Args:
        logits: (batch, seq_len, vocab_size)
        targets: (batch, seq_len)
        gamma: focusing parameter. 0 = standard CE. Typical: 1.0, 2.0, 5.0.
        ignore_index: target value to ignore.

    Returns:
        Scalar float: mean focal loss.
    """
    raise NotImplementedError("Implement focal_loss")
