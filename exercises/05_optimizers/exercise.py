"""
Exercise 05: Optimizers
=======================

Implement optimizers from scratch. This tests deep understanding of how
gradient-based optimization actually works — not just calling torch.optim.

Understanding optimizers is critical for:
- Debugging training instability (is it the optimizer or the model?)
- Choosing hyperparameters (why does AdamW use weight_decay=0.01?)
- Understanding papers that propose new optimization methods

Do NOT use torch.optim internals. Build everything from torch.Tensor operations.

Dependencies: torch, math
"""

import math
import torch
from typing import List, Dict, Tuple, Iterable


class SGDWithMomentum:
    """Stochastic Gradient Descent with momentum.

    Momentum helps accelerate SGD in the relevant direction and dampens
    oscillations. It does this by accumulating a velocity vector in the
    direction of persistent gradient components.

    Update rule:
        v_t = momentum * v_{t-1} + grad
        param = param - lr * v_t

    This is the "classical momentum" formulation (not Nesterov).
    Initialize velocity buffers to zero on the first step.

    Attributes:
        params: List of parameters to optimize.
        lr: Learning rate.
        momentum: Momentum factor (typically 0.9).
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 0.01,
        momentum: float = 0.9,
    ):
        """Initialize SGD with momentum.

        Args:
            params: Iterable of parameters to optimize. Store as a list.
            lr: Learning rate.
            momentum: Momentum coefficient.
        """
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.velocity = [torch.zeros_like(p) for p in self.params]

    def step(self):
        """Perform a single optimization step.

        For each parameter with a gradient:
            1. Get or initialize the velocity buffer (zeros on first call)
            2. Update velocity: v = momentum * v + grad
            3. Update parameter: param = param - lr * v

        Use torch.no_grad() to prevent tracking these operations.
        Modify parameters in-place using .data or within no_grad context.
        """
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is not None:
                    self.velocity[i] = self.momentum * self.velocity[i] + p.grad
                    p.data -= self.lr * self.velocity[i]
        

    def zero_grad(self):
        """Zero out gradients for all parameters.

        Set p.grad to None for each parameter (preferred over .zero_()
        for memory efficiency, but either approach is acceptable).
        """
        for p in self.params:
            p.grad = None


class AdamW:
    """AdamW optimizer (Adam with decoupled weight decay).

    AdamW is the standard optimizer for training LLMs. It maintains
    per-parameter first and second moment estimates and uses them
    to adapt the learning rate for each parameter.

    Key difference from Adam: weight decay is applied directly to
    the parameters, NOT added to the gradient. This is "decoupled"
    weight decay and leads to better regularization.

    Update rule (at step t):
        m_t = beta1 * m_{t-1} + (1 - beta1) * grad          # first moment
        v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2        # second moment
        m_hat = m_t / (1 - beta1^t)                          # bias correction
        v_hat = v_t / (1 - beta2^t)                          # bias correction
        param = param - lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * param)

    Note: The weight decay term is applied OUTSIDE the adaptive learning rate.
    This is what makes it "decoupled" compared to L2 regularization in Adam.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        """Initialize AdamW.

        Store all hyperparameters and prepare state dictionaries for
        first moment (m), second moment (v), and step count.

        Args:
            params: Iterable of parameters to optimize.
            lr: Learning rate.
            betas: Coefficients for computing running averages of
                   gradient (beta1) and its square (beta2).
            eps: Small constant for numerical stability in denominator.
            weight_decay: Decoupled weight decay coefficient.
        """
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.mt = [torch.zeros_like(p) for p in self.params]
        self.vt = [torch.zeros_like(p) for p in self.params]
        self.step_count = 0

    def step(self):
        """Perform a single optimization step.

        For each parameter with a gradient:
            1. Increment step count
            2. Update biased first moment estimate (m)
            3. Update biased second moment estimate (v)
            4. Compute bias-corrected first and second moments
            5. Update parameter with adaptive learning rate
            6. Apply decoupled weight decay

        Use torch.no_grad() context to prevent tracking.
        Initialize moment buffers to zeros on first step.

        The weight decay update should be:
            param = param - lr * weight_decay * param
        This is applied IN ADDITION to the Adam update, not instead of it.

        Update rule (at step t):
        m_t = beta1 * m_{t-1} + (1 - beta1) * grad          # first moment
        v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2        # second moment
        m_hat = m_t / (1 - beta1^t)                          # bias correction
        v_hat = v_t / (1 - beta2^t)                          # bias correction
        param = param - lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * param)
        """
        self.step_count += 1
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is not None:
                    self.mt[i] = self.b1 * self.mt[i] + (1-self.b1) * p.grad
                    self.vt[i] = self.b2 * self.vt[i] + (1-self.b2) * p.grad ** 2
                    mh = self.mt[i] / (1 - self.b1 ** self.step_count)
                    vh = self.vt[i] / (1 - self.b2 ** self.step_count)
                    p.data -= self.lr * (mh / (torch.sqrt(vh) + self.eps) + self.weight_decay * p.data)


    def zero_grad(self):
        """Zero out gradients for all parameters."""
        for p in self.params:
            p.grad = None



def cosine_lr_schedule(
    step: int,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Compute learning rate using cosine decay with linear warmup.

    This is the standard LR schedule for training LLMs (GPT, LLaMA, etc.).

    Schedule:
        - For step < warmup_steps: linear warmup from 0 to max_lr
          lr = max_lr * (step / warmup_steps)

        - For step >= warmup_steps: cosine decay from max_lr to min_lr
          progress = (step - warmup_steps) / (total_steps - warmup_steps)
          lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))

    Args:
        step: Current training step (0-indexed).
        total_steps: Total number of training steps.
        warmup_steps: Number of warmup steps.
        max_lr: Peak learning rate (reached at end of warmup).
        min_lr: Minimum learning rate (reached at end of training).

    Returns:
        Learning rate for the given step as a Python float.
    """
    if step < warmup_steps:
        return max_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
