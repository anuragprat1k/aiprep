"""
Exercise 10: Gradient Accumulation
====================================

Implement gradient accumulation to simulate larger batch sizes with limited memory.

WHY gradient accumulation matters:
    In LLM training, the effective batch size significantly affects training
    dynamics. Larger batches produce more stable gradient estimates and often
    lead to better convergence. However, a single GPU may not have enough
    memory to process a large batch at once.

    Gradient accumulation solves this: instead of processing one large batch,
    we process several smaller "micro-batches" and accumulate their gradients
    before taking an optimizer step. The key mathematical insight is:

        grad(L_big_batch) = (1/N) * sum(grad(L_micro_batch_i))

    To achieve this correctly, the loss for each micro-batch must be divided
    by the number of accumulation steps. This ensures the accumulated gradient
    is equivalent to the gradient from a single large batch.

    Effective batch size = micro_batch_size * accumulation_steps * num_gpus

Dependencies: torch
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SimpleTransformerLM(nn.Module):
    """A minimal transformer language model for testing.

    This model is provided for you — no need to implement it.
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
    """Execute a training step with gradient accumulation.

    This function processes multiple micro-batches, accumulates gradients,
    then performs a single optimizer step. The gradients from all micro-batches
    should be equivalent to processing one large batch.

    CRITICAL: The loss for each micro-batch must be divided by accumulation_steps.
    Without this division, the accumulated gradients would be accumulation_steps
    times too large compared to a single large batch.

    Steps:
        1. Set model to training mode
        2. Zero all gradients
        3. For each micro-batch (up to accumulation_steps):
           a. Move 'input_ids' and 'labels' to device
           b. Forward pass: get logits from model
           c. Compute cross-entropy loss (reshape logits and labels appropriately)
           d. Divide loss by accumulation_steps
           e. Backward pass (this ACCUMULATES gradients, not replaces them)
           f. Track the un-divided loss for reporting
        4. Compute gradient norm (L2 norm of all parameter gradients)
        5. Optimizer step
        6. Return average loss and gradient norm

    Args:
        model: The language model.
        optimizer: PyTorch optimizer.
        batches: List of micro-batch dicts, each with 'input_ids' and 'labels'.
            len(batches) should be >= accumulation_steps.
        device: Device to run on.
        accumulation_steps: Number of micro-batches to accumulate before stepping.

    Returns:
        Dict with:
            'loss': float — average loss across micro-batches (NOT divided by accum steps)
            'grad_norm': float — L2 gradient norm after accumulation
    """
    model.train()
    loss = 0
    optimizer.zero_grad()
    for idx in range(accumulation_steps):
        batch = batches[idx]
        input_ids, labels = batch['input_ids'].to(device), batch['labels'].to(device)
        logits = model(input_ids) # B,T,V
        B,T,V = logits.shape
        _loss = F.cross_entropy(logits.view(B*T,-1), labels.view(B*T))
        loss += _loss.item()
        dloss = _loss / accumulation_steps
        dloss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return {'loss': loss / accumulation_steps, 'grad_norm': grad_norm.item()}


def effective_batch_size(
    micro_batch_size: int,
    accumulation_steps: int,
    num_gpus: int = 1,
) -> int:
    """Calculate the effective (simulated) batch size.

    When training with gradient accumulation across multiple GPUs,
    the effective batch size is:
        effective = micro_batch_size * accumulation_steps * num_gpus

    This is the batch size that the optimizer "sees" in terms of
    gradient statistics. It's important for:
        - Learning rate scaling (larger batch -> possibly larger LR)
        - Comparing training runs with different hardware setups
        - Reproducing results from papers

    Args:
        micro_batch_size: Number of samples per micro-batch.
        accumulation_steps: Number of gradient accumulation steps.
        num_gpus: Number of GPUs used in data-parallel training.

    Returns:
        Effective batch size as an integer.
    """
    return micro_batch_size * accumulation_steps * num_gpus


def train_epoch_with_accumulation(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader,
    device: torch.device,
    accumulation_steps: int,
    max_grad_norm: float = 1.0,
) -> list[dict]:
    """Train for one epoch with gradient accumulation and gradient clipping.

    This implements a full training epoch where:
    - Micro-batches are grouped into chunks of accumulation_steps
    - Gradients are accumulated within each chunk
    - Gradient clipping is applied after accumulation, before optimizer step
    - One optimizer step per chunk (not per micro-batch)

    Algorithm:
        1. Set model to training mode
        2. Iterate over the dataloader
        3. For each micro-batch:
           a. Forward pass and compute loss
           b. Divide loss by accumulation_steps
           c. Backward pass (accumulates gradients)
           d. Track loss for reporting
        4. Every accumulation_steps micro-batches:
           a. Clip gradients using torch.nn.utils.clip_grad_norm_
           b. Optimizer step
           c. Zero gradients
           d. Record metrics (average loss, gradient norm)
        5. Handle the last incomplete chunk: if there are leftover micro-batches
           that don't fill a complete accumulation chunk, still do an optimizer
           step for them (adjusting the loss division accordingly).

    Args:
        model: The language model.
        optimizer: PyTorch optimizer.
        dataloader: Iterable of batch dicts with 'input_ids' and 'labels'.
        device: Device to run on.
        accumulation_steps: Number of micro-batches per optimizer step.
        max_grad_norm: Maximum gradient norm for clipping.

    Returns:
        List of dicts (one per optimizer step), each with:
            'loss': float — average loss for the accumulated micro-batches
            'grad_norm': float — gradient norm (pre-clipping)
    """
    model.train()
    optimizer.zero_grad()
    mb_step = 0
    step_metrics = []

    for batch in dataloader:
        total_loss = 0
        mb_step += 1
        input_ids, labels = batch['input_ids'].to(device), batch['labels'].to(device)
        logits = model(input_ids)
        B,T,V = logits.shape
        loss = F.cross_entropy(logits.view(B*T,-1), labels.view(B*T))
        total_loss += loss.item()
        scaled_loss = loss/accumulation_steps
        scaled_loss.backward()

        if mb_step == accumulation_steps:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            step_metrics.append({'loss': total_loss/accumulation_steps, 'grad_norm': grad_norm.item()})
            mb_step = 0
    
    if mb_step > 0 and mb_step < accumulation_steps:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
        step_metrics.append({'loss': total_loss/mb_step, 'grad_norm': grad_norm.item()})
        mb_step = 0

    return step_metrics