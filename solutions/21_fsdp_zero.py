"""
Solution 21: Fully Sharded Data Parallel (FSDP) and ZeRO Optimizer
"""

from typing import Optional

import torch


def reduce_scatter(shards: list[torch.Tensor]) -> list[torch.Tensor]:
    world_size = len(shards)
    total = sum(shards)
    chunk_size = total.shape[0] // world_size
    return [total[i * chunk_size : (i + 1) * chunk_size].clone() for i in range(world_size)]


def all_gather(shards: list[torch.Tensor]) -> list[torch.Tensor]:
    full = torch.cat(shards, dim=0)
    return [full.clone() for _ in shards]


def zero_memory_per_gpu(
    num_params: int,
    world_size: int,
    mixed_precision: bool = True,
) -> dict[str, float]:
    param_bytes = 2 if mixed_precision else 4
    grad_bytes = param_bytes
    opt_bytes = 12  # fp32: master copy (4) + momentum (4) + variance (4)

    baseline = (param_bytes + grad_bytes + opt_bytes) * num_params
    zero1 = (param_bytes + grad_bytes) * num_params + opt_bytes * num_params / world_size
    zero2 = param_bytes * num_params + (grad_bytes + opt_bytes) * num_params / world_size
    zero3 = (param_bytes + grad_bytes + opt_bytes) * num_params / world_size

    return {
        "baseline": baseline,
        "zero1": zero1,
        "zero2": zero2,
        "zero3": zero3,
    }


def fsdp_forward(
    x: torch.Tensor,
    weight_shards: list[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Step 1: All-gather weight shards to reconstruct the full weight matrix.
    weight = torch.cat(weight_shards, dim=0)
    # Step 2: Compute the linear transformation.
    output = x @ weight.t()
    if bias is not None:
        output = output + bias
    # Step 3: Return output and the gathered weight (needed for backward).
    return output, weight


def fsdp_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    world_size: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    # Gradient w.r.t. input: grad_input = grad_output @ weight
    grad_input = grad_output @ weight

    # Gradient w.r.t. weight: grad_weight = grad_output^T @ x
    # Reshape to 2D for matmul if needed (handles batched inputs).
    go_2d = grad_output.reshape(-1, grad_output.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    grad_weight = go_2d.t() @ x_2d

    # ReduceScatter: simulate by splitting grad_weight into world_size shards.
    # (In real distributed training, each GPU contributes its own grad_weight
    # from its data shard; here we model the reduce as world_size * our value,
    # then scatter.)
    chunk_size = grad_weight.shape[0] // world_size
    grad_weight_shards = [
        grad_weight[i * chunk_size : (i + 1) * chunk_size].clone()
        for i in range(world_size)
    ]

    return grad_input, grad_weight_shards
