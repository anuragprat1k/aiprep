"""
Exercise 24: Distributed Primitives — Collective Operations API Drill
======================================================================

Drill the exact API signatures and gotchas of every major torch.distributed
collective operation using the real gloo backend on CPU.

KEY GOTCHAS to internalize:
    - all_reduce is IN-PLACE (modifies the input tensor)
    - all_gather requires PRE-ALLOCATED output tensor list
    - reduce_scatter requires PRE-ALLOCATED output tensor
    - ReduceOp enum: dist.ReduceOp.SUM, .MAX, .MIN, .PRODUCT
    - group= must be passed as keyword argument
    - broadcast requires src= keyword argument

Dependencies: torch, torch.distributed
"""

import torch
import torch.distributed as dist


def do_all_reduce(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
) -> torch.Tensor:
    """All-reduce the tensor across all ranks in the group.

    IMPORTANT: dist.all_reduce is IN-PLACE — it modifies the input tensor.

    Args:
        tensor: Input tensor (will be modified in-place with the reduced result).
        group: Process group to reduce across.
        op: Reduction operation (SUM, MAX, MIN, PRODUCT).

    Returns:
        The same tensor, now containing the reduced result on all ranks.
    """
    dist.all_reduce(tensor, op, group)
    return tensor


def do_all_gather(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    world_size: int,
) -> list[torch.Tensor]:
    """All-gather tensors from all ranks into a list.

    IMPORTANT: You must PRE-ALLOCATE the output list of tensors before calling
    dist.all_gather. Each element must have the same shape as the input tensor.

    Args:
        tensor: Local tensor to gather from this rank.
        group: Process group to gather across.
        world_size: Number of ranks in the group.

    Returns:
        List of world_size tensors, one from each rank.
    """
    output = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(output, tensor, group)
    return output


def do_reduce_scatter(
    input_list: list[torch.Tensor],
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Reduce-scatter: reduce across ranks, then scatter chunks.

    Each rank provides a list of tensors (one per rank). The operation
    reduces element-wise across ranks, then scatters the i-th chunk to rank i.

    IMPORTANT: You must PRE-ALLOCATE the output tensor before calling
    dist.reduce_scatter.

    Args:
        input_list: List of tensors to reduce and scatter. Each tensor has
            the same shape. Length must equal the world size.
        group: Process group.

    Returns:
        Output tensor (this rank's scattered chunk after reduction).
    """
    output = torch.zeros_like(input_list[0])
    dist.reduce_scatter(output, input_list, group=group)
    return output


def do_broadcast(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    src: int = 0,
) -> torch.Tensor:
    """Broadcast a tensor from src rank to all ranks.

    IMPORTANT: dist.broadcast is IN-PLACE and requires the src= keyword.

    Args:
        tensor: Tensor to broadcast. On the src rank this contains the data;
            on other ranks it will be overwritten.
        group: Process group.
        src: Global rank of the source process.

    Returns:
        The tensor, now containing the src rank's data on all ranks.
    """
    dist.broadcast(tensor, src, group)
    return tensor


def do_gather_and_scatter(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    world_size: int,
) -> torch.Tensor:
    """Demonstrate combining gather + scatter in sequence.

    Step 1: All-gather the tensor from all ranks.
    Step 2: Sum all gathered tensors element-wise.
    Step 3: Broadcast the result from rank 0.

    This is functionally equivalent to all_reduce(SUM), but implemented
    manually to practice composing primitives.

    Args:
        tensor: Local input tensor.
        group: Process group.
        world_size: Number of ranks.

    Returns:
        Tensor containing the sum of all ranks' inputs (same on every rank).
    """
    tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor, group)
    summed = torch.stack(tensor_list).sum(dim=0)
    tensor.copy_(summed)
    dist.broadcast(tensor, src=0, world_size=world_size)
    return tensor
