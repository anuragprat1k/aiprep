"""
Solution 20: DDP with real torch.distributed
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def ddp_broadcast_params(
    params: list[torch.Tensor],
    src: int,
    group: dist.ProcessGroup,
) -> None:
    for p in params:
        dist.broadcast(p, src=src, group=group)


def ddp_sync_gradients(
    grads: list[torch.Tensor],
    group: dist.ProcessGroup,
) -> None:
    world_size = dist.get_world_size(group)
    for g in grads:
        dist.all_reduce(g, op=dist.ReduceOp.SUM, group=group)
        g.div_(world_size)


def ddp_step(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    lr: float,
    group: dist.ProcessGroup,
) -> None:
    ddp_sync_gradients(grads, group)
    for p, g in zip(params, grads):
        p.sub_(g, alpha=lr)
