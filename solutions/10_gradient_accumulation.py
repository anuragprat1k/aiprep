"""
Solution 10: Gradient Accumulation
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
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
            d_model, nhead, dim_feedforward=256, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        x = self.transformer(x)
        return self.lm_head(x)


def train_step_with_accumulation(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: list[dict],
    device: torch.device,
    accumulation_steps: int,
) -> dict:
    """Execute a training step with gradient accumulation."""
    model.train()
    optimizer.zero_grad()

    total_loss = 0.0

    for i in range(accumulation_steps):
        batch = batches[i]
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # Forward pass
        logits = model(input_ids)

        # Compute loss
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
        )

        # Divide by accumulation steps to keep gradients equivalent
        scaled_loss = loss / accumulation_steps

        # Backward pass (gradients accumulate)
        scaled_loss.backward()

        # Track un-scaled loss for reporting
        total_loss += loss.item()

    # Compute gradient norm
    total_norm_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm_sq += p.grad.data.norm(2).item() ** 2
    grad_norm = math.sqrt(total_norm_sq)

    # Optimizer step
    optimizer.step()

    return {
        "loss": total_loss / accumulation_steps,
        "grad_norm": grad_norm,
    }


def effective_batch_size(
    micro_batch_size: int,
    accumulation_steps: int,
    num_gpus: int = 1,
) -> int:
    """Calculate the effective (simulated) batch size."""
    return micro_batch_size * accumulation_steps * num_gpus


def train_epoch_with_accumulation(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader,
    device: torch.device,
    accumulation_steps: int,
    max_grad_norm: float = 1.0,
) -> list[dict]:
    """Train for one epoch with gradient accumulation and gradient clipping."""
    model.train()
    optimizer.zero_grad()

    step_metrics = []
    accumulated_loss = 0.0
    micro_step_count = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # Forward pass
        logits = model(input_ids)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
        )

        # Scale loss and backward
        scaled_loss = loss / accumulation_steps
        scaled_loss.backward()

        accumulated_loss += loss.item()
        micro_step_count += 1

        # Every accumulation_steps micro-batches, do an optimizer step
        if micro_step_count == accumulation_steps:
            # Compute gradient norm before clipping
            total_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm_sq += p.grad.data.norm(2).item() ** 2
            grad_norm = math.sqrt(total_norm_sq)

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            # Optimizer step
            optimizer.step()
            optimizer.zero_grad()

            # Record metrics
            step_metrics.append({
                "loss": accumulated_loss / micro_step_count,
                "grad_norm": grad_norm,
            })

            # Reset accumulators
            accumulated_loss = 0.0
            micro_step_count = 0

    # Handle leftover micro-batches
    if micro_step_count > 0:
        # Gradients were already scaled by 1/accumulation_steps during backward,
        # but we only processed micro_step_count < accumulation_steps batches.
        # The gradients are already accumulated but slightly under-scaled.
        # We need to adjust: multiply grads by accumulation_steps/micro_step_count
        # to correct the scaling.
        scale_correction = accumulation_steps / micro_step_count
        for p in model.parameters():
            if p.grad is not None:
                p.grad.data.mul_(scale_correction)

        # Compute gradient norm
        total_norm_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm_sq += p.grad.data.norm(2).item() ** 2
        grad_norm = math.sqrt(total_norm_sq)

        # Clip and step
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

        step_metrics.append({
            "loss": accumulated_loss / micro_step_count,
            "grad_norm": grad_norm,
        })

    return step_metrics
