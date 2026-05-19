"""
Solution 08 (NumPy): Loss Functions

Pure-NumPy port. All log-softmax computations use the log-sum-exp trick for
numerical stability. `cross_entropy_loss` also returns the analytic gradient
dL/dlogits when asked, so it can be checked against a finite difference.
"""

from typing import Optional

import numpy as np


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically-stable log-softmax: x - max - log(sum(exp(x - max)))."""
    max_logit = np.max(logits, axis=axis, keepdims=True)
    shifted = logits - max_logit
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(log_softmax(logits, axis=axis))


def cross_entropy_loss(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
    return_grad: bool = False,
):
    """Manual cross-entropy with numerical stability and optional gradient."""
    batch, seq_len, vocab_size = logits.shape

    logits_2d = logits.reshape(-1, vocab_size)
    targets_1d = targets.reshape(-1).astype(np.int64)

    log_sm = log_softmax(logits_2d, axis=-1)  # (N, V)

    mask = targets_1d != ignore_index
    safe_targets = np.where(mask, targets_1d, 0)

    n = logits_2d.shape[0]
    rows = np.arange(n)
    log_probs = log_sm[rows, safe_targets]  # (N,)

    loss_per = -log_probs * mask
    num_valid = max(int(mask.sum()), 1)
    loss = loss_per.sum() / num_valid

    if not return_grad:
        return float(loss)

    # dL/dlogits = (softmax - one_hot) / num_valid for valid rows, else 0.
    probs = np.exp(log_sm)  # (N, V)
    grad = probs.copy()
    grad[rows, safe_targets] -= 1.0
    grad *= mask[:, None]
    grad /= num_valid
    return float(loss), grad.reshape(logits.shape)


def cross_entropy_with_label_smoothing(
    logits: np.ndarray,
    targets: np.ndarray,
    smoothing: float = 0.1,
    ignore_index: int = -100,
) -> float:
    """Cross-entropy loss with label smoothing."""
    batch, seq_len, vocab_size = logits.shape

    logits_2d = logits.reshape(-1, vocab_size)
    targets_1d = targets.reshape(-1).astype(np.int64)

    log_sm = log_softmax(logits_2d, axis=-1)

    mask = targets_1d != ignore_index
    safe_targets = np.where(mask, targets_1d, 0)

    n = logits_2d.shape[0]
    rows = np.arange(n)

    nll = -log_sm[rows, safe_targets]  # hard part
    smooth_loss = -log_sm.mean(axis=-1)  # uniform term

    loss_per = (1.0 - smoothing) * nll + smoothing * smooth_loss
    loss_per = loss_per * mask
    num_valid = max(int(mask.sum()), 1)
    return float(loss_per.sum() / num_valid)


def kl_divergence(
    p_logits: np.ndarray,
    q_logits: np.ndarray,
) -> float:
    """Compute KL divergence KL(P || Q) from logits."""
    log_p = log_softmax(p_logits, axis=-1)
    log_q = log_softmax(q_logits, axis=-1)
    p = np.exp(log_p)

    kl = (p * (log_p - log_q)).sum(axis=-1)
    return float(kl.mean())


def focal_loss(
    logits: np.ndarray,
    targets: np.ndarray,
    gamma: float = 2.0,
    ignore_index: int = -100,
) -> float:
    """Compute focal loss for handling class imbalance."""
    batch, seq_len, vocab_size = logits.shape

    logits_2d = logits.reshape(-1, vocab_size)
    targets_1d = targets.reshape(-1).astype(np.int64)

    log_sm = log_softmax(logits_2d, axis=-1)

    mask = targets_1d != ignore_index
    safe_targets = np.where(mask, targets_1d, 0)

    n = logits_2d.shape[0]
    rows = np.arange(n)

    log_pt = log_sm[rows, safe_targets]
    pt = np.exp(log_pt)
    focal_weight = np.power(1.0 - pt, gamma)
    loss_per = -focal_weight * log_pt

    loss_per = loss_per * mask
    num_valid = max(int(mask.sum()), 1)
    return float(loss_per.sum() / num_valid)
