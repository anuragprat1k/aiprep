"""
Exercise 20: Data Parallel Training (DDP) with real torch.distributed
======================================================================

Implement broadcast-init and gradient averaging for DDP using REAL
torch.distributed collectives on the gloo backend. Each worker holds a
full replica of the model, processes a different data shard, and the
collective ops keep parameters/gradients in sync.

DDP training step:
    1. Broadcast initial weights from rank 0 so every replica starts identical.
    2. Each rank runs forward+backward on its own data shard.
    3. All-reduce SUM on gradients, then divide by world_size → mean grad.
    4. Every rank runs the optimizer step with the now-identical mean grads,
       so parameters stay in sync without further communication.

KEY GOTCHAS:
    - dist.broadcast and dist.all_reduce are IN-PLACE.
    - Pass `group=group` as a keyword argument.
    - After all_reduce SUM, divide by dist.get_world_size(group) for the mean.

Dependencies: torch, torch.distributed
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def ddp_broadcast_params(
    params: list[torch.Tensor],
    src: int,
    group: dist.ProcessGroup,
) -> None:
    """Broadcast each parameter tensor from rank `src` to every rank, in place.

    Used once at startup so all replicas begin with identical weights.

    Args:
        params: List of parameter tensors on THIS rank. On src they hold
            the canonical values; on other ranks they'll be overwritten.
        src: Source rank (typically 0).
        group: Process group.
    """
    for param in params:
        dist.broadcast(param, src=src, group=group)


def ddp_sync_gradients(
    grads: list[torch.Tensor],
    group: dist.ProcessGroup,
) -> None:
    """Average gradients across ranks, in place.

    Steps:
        1. dist.all_reduce(SUM) on each gradient tensor.
        2. Divide each grad by dist.get_world_size(group) → mean.

    After this call, every rank's `grads` list contains the same mean
    gradients (so an optimizer step on any rank produces identical new
    parameters).

    Args:
        grads: Per-parameter gradient tensors on THIS rank. Modified in place.
        group: Process group to average over.
    """
    for grad in grads:
        dist.all_reduce(grad, group=group)
        grad.div_(dist.get_world_size(group=group))


def ddp_step(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    lr: float,
    group: dist.ProcessGroup,
) -> None:
    """One SGD step with synchronized gradients.

    Sync grads across the group, then apply `param -= lr * grad` in place.

    Args:
        params: Parameter tensors on THIS rank (modified in place).
        grads: Gradient tensors on THIS rank (modified in place by sync).
        lr: Learning rate.
        group: Process group.
    """
    ddp_sync_gradients(grads, group)
    for param, grad in zip(params, grads):
        param -= lr * grad
