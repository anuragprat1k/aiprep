"""
Exercise 03: Training Loop
==========================

Implement the core training loop components for a language model.
These are the functions you'd write when building a training pipeline
from scratch -- critical for understanding what frameworks like HuggingFace
Trainer do under the hood.

Key concepts:
- Forward pass -> loss computation -> backward pass -> optimizer step
- Gradient clipping for training stability
- Mixed-precision training with autocast + GradScaler
- Gradient norm monitoring (essential for debugging training)

Dependencies: torch
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from typing import Optional


# =============================================================================
# PROVIDED MODEL -- do NOT modify, just use it
# =============================================================================


class SimpleTransformerLM(nn.Module):
    """A minimal transformer language model for testing.

    This model is provided for you -- no need to implement it.
    It takes input_ids of shape (batch, seq_len) and returns logits of shape
    (batch, seq_len, vocab_size).
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        x = self.transformer(x)
        return self.lm_head(x)


# =============================================================================
# IMPLEMENT THESE
# =============================================================================


def compute_gradient_norm(model: nn.Module) -> float:
    """Compute the total L2 norm of all gradients in the model.

    This is a key diagnostic metric during training. If gradient norms are
    very large, training may be unstable (exploding gradients). If they're
    near zero, the model may have vanishing gradients.

    The total gradient norm is the square root of the sum of squared
    per-parameter gradient norms:

        total_norm = sqrt( sum( ||p.grad||_2^2  for p in parameters if p.grad is not None ) )

    Expanding ||p.grad||_2^2 = sum of squared elements in p.grad.

    Steps:
        1. Initialize a running sum of squared norms.
        2. For each parameter p in model.parameters():
           - Skip if p.grad is None.
           - Compute ||p.grad||_2 (the L2 / Frobenius norm of the gradient tensor).
           - Add its square to the running sum.
        3. Return sqrt of the running sum.

    Args:
        model: PyTorch model, typically after loss.backward() has been called.

    Returns:
        Total L2 gradient norm as a Python float.
        Returns 0.0 if no parameter has a gradient.
    """
    grad_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            grad_norm += torch.linalg.norm(p.grad) ** 2
    return math.sqrt(grad_norm)


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    """Clip gradients by global norm, return the original norm.

    Gradient clipping rescales ALL gradients uniformly so that the total
    L2 norm does not exceed max_norm. This preserves gradient direction
    while bounding magnitude -- crucial for training stability in LLMs.

    Algorithm:
        1. Compute the current total gradient norm (use compute_gradient_norm).
        2. If total_norm > max_norm:
           a. Compute clip_coef = max_norm / total_norm
           b. Multiply every parameter's .grad.data by clip_coef
              (only for parameters whose .grad is not None).
        3. If total_norm <= max_norm: do nothing to the gradients.
        4. Return the ORIGINAL (pre-clipping) total norm.

    This is mathematically equivalent to:
        new_grad = grad * min(1, max_norm / ||grad||)

    After clipping, compute_gradient_norm(model) should be <= max_norm
    (within floating-point tolerance).

    Args:
        model: PyTorch model with computed gradients.
        max_norm: Maximum allowed total gradient norm.

    Returns:
        The original (pre-clipping) total gradient norm as a Python float.
    """
    total_norm = compute_gradient_norm(model)
    if total_norm > max_norm:
        clip_coef = max_norm / total_norm
        for p in model.parameters():
            if p.grad is not None:
                p.grad.data.mul_(clip_coef)
    return total_norm



def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
) -> dict:
    """Execute a single training step for a language model.

    This is the core training loop body. Understanding every line here is
    essential -- interviewers love asking about the order of operations and
    what each step does.

    Standard (FP32) path:
        1. model.train()                    -- enable dropout, batch-norm, etc.
        2. optimizer.zero_grad()            -- clear stale gradients
        3. Move batch['input_ids'] and batch['labels'] to device
        4. logits = model(input_ids)        -- forward pass
        5. Reshape logits to (batch*seq_len, vocab_size) and labels to
           (batch*seq_len,), then compute F.cross_entropy(logits_flat, labels_flat)
        6. loss.backward()                  -- backward pass, computes gradients
        7. Compute gradient norm (call compute_gradient_norm)
        8. optimizer.step()                 -- update parameters

    Mixed-precision path (when scaler is not None):
        1-3 same as above
        4. Wrap forward + loss computation inside torch.cuda.amp.autocast()
        5. scaler.scale(loss).backward()
        6. scaler.unscale_(optimizer)       -- unscale grads before norm computation
        7. Compute gradient norm
        8. scaler.step(optimizer)
        9. scaler.update()

    Args:
        model: The language model (e.g., SimpleTransformerLM).
        optimizer: PyTorch optimizer (Adam, SGD, etc.).
        batch: Dict with keys:
            'input_ids': LongTensor of shape (batch_size, seq_len)
            'labels':    LongTensor of shape (batch_size, seq_len)
        device: Target device (torch.device('cpu') or torch.device('cuda')).
        scaler: Optional GradScaler for mixed-precision (AMP) training.
                If None, use standard FP32 training.

    Returns:
        Dict with:
            'loss': float -- the scalar loss value for this step
            'grad_norm': float -- the total gradient L2 norm (before optimizer.step)
    """
    model.train()
    optimizer.zero_grad()
    input_ids = batch['input_ids'].to(device)
    labels = batch['labels'].to(device)
    if scaler is None:
        logits = model(input_ids)
        # F.cross_entropy expects 2D inputs of shape (N,C) and (N,)
        loss = F.cross_entropy(logits.permute(0,2,1), labels)
        loss.backward()
        norm = compute_gradient_norm(model)
        optimizer.step()
    else:
        with torch.cuda.amp.autocast():
            logits = model(input_ids)
            loss = F.cross_entropy(logits.permute(0,2,1), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer) 
        norm = compute_gradient_norm(model)
        scaler.step(optimizer)
        scaler.update()
    
    return {'loss': loss.item(), 'grad_norm': norm}