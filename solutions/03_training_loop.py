"""
Solution 03: Training Loop
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from typing import Optional


class SimpleTransformerLM(nn.Module):
    """A minimal transformer language model for testing."""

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


def compute_gradient_norm(model: nn.Module) -> float:
    """Compute the total L2 norm of all gradients in the model."""
    total_norm_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm_sq += p.grad.data.norm(2).item() ** 2
    return math.sqrt(total_norm_sq)


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    """Clip gradients by global norm."""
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
    """Execute a single training step."""
    model.train()
    optimizer.zero_grad()

    # Move batch to device
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)

    if scaler is not None:
        # Mixed-precision training
        with autocast():
            logits = model(input_ids)
            # Reshape for cross-entropy: (batch*seq, vocab) and (batch*seq,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = compute_gradient_norm(model)
        scaler.step(optimizer)
        scaler.update()
    else:
        # Standard training
        logits = model(input_ids)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
        )
        loss.backward()
        grad_norm = compute_gradient_norm(model)
        optimizer.step()

    return {
        "loss": loss.item(),
        "grad_norm": grad_norm,
    }
