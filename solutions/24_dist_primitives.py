"""
Solutions for Exercise 24: Distributed Primitives
"""

import torch
import torch.distributed as dist


def do_all_reduce(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
) -> torch.Tensor:
    dist.all_reduce(tensor, op=op, group=group)
    return tensor


def do_all_gather(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    world_size: int,
) -> list[torch.Tensor]:
    tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor, group=group)
    return tensor_list


def do_reduce_scatter(
    input_list: list[torch.Tensor],
    group: dist.ProcessGroup,
) -> torch.Tensor:
    output = torch.zeros_like(input_list[0])
    dist.reduce_scatter(output, input_list, group=group)
    return output


def do_broadcast(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    src: int = 0,
) -> torch.Tensor:
    dist.broadcast(tensor, src=src, group=group)
    return tensor


def do_gather_and_scatter(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    world_size: int,
) -> torch.Tensor:
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor, group=group)
    result = torch.stack(gathered).sum(dim=0)
    # Copy result into tensor for broadcast (broadcast is in-place)
    tensor.copy_(result)
    dist.broadcast(tensor, src=0, group=group)
    return tensor
