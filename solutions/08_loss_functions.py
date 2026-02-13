"""
Solution 08: Loss Functions
"""

import torch
import torch.nn.functional as F


def cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute cross-entropy loss manually with numerical stability."""
    batch, seq_len, vocab_size = logits.shape

    # Reshape: (batch * seq_len, vocab_size) and (batch * seq_len,)
    logits_2d = logits.reshape(-1, vocab_size)
    targets_1d = targets.reshape(-1)

    # Log-sum-exp trick for numerical stability
    max_logit, _ = logits_2d.max(dim=-1, keepdim=True)
    shifted = logits_2d - max_logit
    log_sum_exp = shifted.exp().sum(dim=-1, keepdim=True).log()
    log_softmax = shifted - log_sum_exp  # (N, vocab_size)

    # Gather log probability of target class
    # Need to clamp targets for gather (ignore_index may be negative)
    safe_targets = targets_1d.clone()
    mask = targets_1d != ignore_index
    safe_targets[~mask] = 0

    log_probs = log_softmax.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)

    # Negate and mask
    loss = -log_probs
    loss = loss * mask.float()

    # Average over non-ignored positions
    num_valid = mask.sum().clamp(min=1)
    return loss.sum() / num_valid


def cross_entropy_with_label_smoothing(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float = 0.1,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Cross-entropy loss with label smoothing."""
    batch, seq_len, vocab_size = logits.shape

    # Reshape
    logits_2d = logits.reshape(-1, vocab_size)
    targets_1d = targets.reshape(-1)

    # Log softmax
    log_softmax = F.log_softmax(logits_2d, dim=-1)

    # Mask for valid positions
    mask = targets_1d != ignore_index
    safe_targets = targets_1d.clone()
    safe_targets[~mask] = 0

    # Hard part: -log_softmax at target class
    nll = -log_softmax.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)

    # Smooth part: -mean(log_softmax) over all classes (uniform distribution term)
    smooth_loss = -log_softmax.mean(dim=-1)

    # Combine
    loss = (1.0 - smoothing) * nll + smoothing * smooth_loss

    # Mask and average
    loss = loss * mask.float()
    num_valid = mask.sum().clamp(min=1)
    return loss.sum() / num_valid


def kl_divergence(
    p_logits: torch.Tensor,
    q_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute KL divergence KL(P || Q) from logits."""
    log_p = F.log_softmax(p_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    p = F.softmax(p_logits, dim=-1)

    # KL(P || Q) = sum_x P(x) * (log P(x) - log Q(x))
    kl = (p * (log_p - log_q)).sum(dim=-1)

    # Average over all positions
    return kl.mean()


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute focal loss for handling class imbalance."""
    batch, seq_len, vocab_size = logits.shape

    # Reshape
    logits_2d = logits.reshape(-1, vocab_size)
    targets_1d = targets.reshape(-1)

    # Log softmax for numerical stability
    log_softmax = F.log_softmax(logits_2d, dim=-1)

    # Mask
    mask = targets_1d != ignore_index
    safe_targets = targets_1d.clone()
    safe_targets[~mask] = 0

    # Gather log(p_t) for the correct class
    log_pt = log_softmax.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)

    # p_t = exp(log(p_t))
    pt = log_pt.exp()

    # Focal weight: (1 - p_t)^gamma
    focal_weight = (1.0 - pt).pow(gamma)

    # Focal loss: -focal_weight * log(p_t)
    loss = -focal_weight * log_pt

    # Mask and average
    loss = loss * mask.float()
    num_valid = mask.sum().clamp(min=1)
    return loss.sum() / num_valid
