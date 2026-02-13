"""
Exercise 08: Loss Functions
============================

Implement loss functions used in language model training from scratch.
Understanding loss functions deeply is critical for:
- Debugging training (is the loss behaving as expected?)
- Implementing distillation (KL divergence)
- Handling class imbalance (focal loss)
- Improving generalization (label smoothing)

Numerical stability is paramount: naive log(softmax(x)) will overflow/underflow.
The log-sum-exp trick is essential: log(sum(exp(x))) = max(x) + log(sum(exp(x - max(x))))

Dependencies: torch
"""

import torch
import torch.nn.functional as F


def cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute cross-entropy loss manually with numerical stability.

    Cross-entropy for classification: L = -log(p_target)
    where p_target = exp(logit_target) / sum(exp(logits))

    For numerical stability, use the log-sum-exp trick:
        log(softmax(x))_i = x_i - max(x) - log(sum(exp(x - max(x))))

    This avoids computing exp() of large numbers which would overflow.

    Steps:
        1. Reshape logits to (N, vocab_size) and targets to (N,) where N = batch * seq_len
        2. For each position, compute log_softmax using the log-sum-exp trick:
           a. max_logit = max(logits, dim=-1)
           b. shifted = logits - max_logit
           c. log_softmax = shifted - log(sum(exp(shifted)))
        3. Gather the log probability of the correct class
        4. Create a mask for positions where target != ignore_index
        5. Average the loss over non-ignored positions only

    Args:
        logits: (batch, seq_len, vocab_size) — raw model output (unnormalized)
        targets: (batch, seq_len) — integer class indices
        ignore_index: Target value to ignore (e.g., padding tokens).

    Returns:
        Scalar tensor: mean cross-entropy loss over non-ignored positions.
    """
    raise NotImplementedError()


def cross_entropy_with_label_smoothing(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float = 0.1,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Cross-entropy loss with label smoothing.

    Label smoothing prevents the model from becoming too confident.
    Instead of a hard target distribution (one-hot), we use:
        target_dist = (1 - smoothing) * one_hot(target) + smoothing / num_classes

    This means:
        - The correct class gets probability (1 - smoothing + smoothing/num_classes)
        - Each wrong class gets probability (smoothing / num_classes)

    The loss becomes:
        L = -(1 - smoothing) * log_softmax[target] - smoothing * mean(log_softmax)

    The second term is equivalent to the uniform distribution component.

    Steps:
        1. Reshape logits to (N, vocab_size) and targets to (N,)
        2. Compute log_softmax (you can use F.log_softmax here, or reuse your trick)
        3. Compute the "hard" part: -log_softmax at the target positions
        4. Compute the "smooth" part: -mean(log_softmax) over all classes
        5. Combine: loss = (1 - smoothing) * hard_loss + smoothing * smooth_loss
        6. Mask out ignore_index positions and average

    Args:
        logits: (batch, seq_len, vocab_size)
        targets: (batch, seq_len)
        smoothing: Label smoothing factor in [0, 1]. 0 = no smoothing (standard CE).
        ignore_index: Target value to ignore.

    Returns:
        Scalar tensor: mean smoothed cross-entropy loss.
    """
    raise NotImplementedError()


def kl_divergence(
    p_logits: torch.Tensor,
    q_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute KL divergence KL(P || Q) from logits.

    KL divergence measures how different distribution P is from Q.
    It is NOT symmetric: KL(P||Q) != KL(Q||P).

    Formula: KL(P || Q) = sum(P(x) * (log P(x) - log Q(x)))

    This is critical for knowledge distillation, where:
        - P = teacher distribution (the "true" distribution we want to match)
        - Q = student distribution (the distribution being trained)

    Steps:
        1. Compute log_softmax of both p_logits and q_logits (last dim)
        2. Compute softmax of p_logits to get P(x)
        3. KL = sum over classes of P(x) * (log P(x) - log Q(x))
        4. Average over all positions (all dims except the last)

    Args:
        p_logits: Logits for distribution P. Shape: (..., num_classes)
        q_logits: Logits for distribution Q. Shape: (..., num_classes)

    Returns:
        Scalar tensor: mean KL divergence.
    """
    raise NotImplementedError()


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute focal loss for handling class imbalance.

    Focal loss down-weights well-classified examples so the model
    focuses on hard, misclassified examples. Originally proposed for
    object detection but useful for any imbalanced classification.

    Formula: FL(p_t) = -(1 - p_t)^gamma * log(p_t)

    Where p_t is the model's estimated probability for the correct class.
    When gamma=0, this is identical to standard cross-entropy.
    When gamma>0, easy examples (p_t close to 1) are down-weighted.

    Steps:
        1. Reshape logits to (N, vocab_size) and targets to (N,)
        2. Compute log_softmax for numerical stability
        3. Gather log(p_t) for the target class
        4. Compute p_t = exp(log(p_t))
        5. Compute focal weight: (1 - p_t)^gamma
        6. Focal loss = -focal_weight * log(p_t)
        7. Mask out ignore_index positions and average

    Args:
        logits: (batch, seq_len, vocab_size)
        targets: (batch, seq_len)
        gamma: Focusing parameter. 0 = standard CE. Typical values: 1.0, 2.0, 5.0
        ignore_index: Target value to ignore.

    Returns:
        Scalar tensor: mean focal loss.
    """
    raise NotImplementedError()
