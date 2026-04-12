"""
Solution 22: Pipeline Parallelism with real torch.distributed (send/recv)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


def pipeline_forward(
    microbatch: Optional[torch.Tensor],
    microbatch_shape: tuple[int, ...],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    rank: int,
    world_size: int,
    group: dist.ProcessGroup,
) -> Optional[torch.Tensor]:
    if rank == 0:
        x = microbatch
    else:
        x = torch.zeros(microbatch_shape, dtype=weight.dtype)
        dist.recv(x, src=rank - 1, group=group)

    out = F.linear(x, weight, bias)

    if rank < world_size - 1:
        dist.send(out.contiguous(), dst=rank + 1, group=group)
        return None
    return out


def gpipe_run(
    microbatches: Optional[list[torch.Tensor]],
    microbatch_shape: tuple[int, ...],
    num_microbatches: int,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    rank: int,
    world_size: int,
    group: dist.ProcessGroup,
) -> Optional[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for i in range(num_microbatches):
        mb = microbatches[i] if (rank == 0 and microbatches is not None) else None
        out = pipeline_forward(
            mb, microbatch_shape, weight, bias, rank, world_size, group,
        )
        if rank == world_size - 1:
            assert out is not None
            outputs.append(out)
    if rank == world_size - 1:
        return torch.cat(outputs, dim=0)
    return None
