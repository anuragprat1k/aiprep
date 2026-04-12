"""
Solution 21: FSDP / ZeRO-3 with real torch.distributed
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


def fsdp_forward(
    x: torch.Tensor,
    weight_shard: torch.Tensor,
    bias: Optional[torch.Tensor],
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor]:
    world_size = dist.get_world_size(group)
    gathered = [torch.zeros_like(weight_shard) for _ in range(world_size)]
    dist.all_gather(gathered, weight_shard, group=group)
    full_weight = torch.cat(gathered, dim=0)
    out = F.linear(x, full_weight, bias)
    return out, full_weight


def fsdp_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    full_weight: torch.Tensor,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor]:
    world_size = dist.get_world_size(group)
    grad_input = grad_output @ full_weight

    go_flat = grad_output.reshape(-1, grad_output.shape[-1])
    x_flat = x.reshape(-1, x.shape[-1])
    grad_weight_full = go_flat.T @ x_flat

    shards = [s.contiguous() for s in grad_weight_full.chunk(world_size, dim=0)]
    grad_weight_shard = torch.zeros_like(shards[0])
    dist.reduce_scatter(grad_weight_shard, shards, group=group)
    return grad_input, grad_weight_shard
