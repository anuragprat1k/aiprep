"""
Solution 20: Data Parallel Training (DDP)
"""

import torch


def all_reduce(shards: list[torch.Tensor]) -> list[torch.Tensor]:
    total = sum(shards)
    return [total.clone() for _ in shards]


def broadcast(tensor: torch.Tensor, num_workers: int) -> list[torch.Tensor]:
    return [tensor.clone() for _ in range(num_workers)]


def ddp_sync_gradients(
    per_worker_grads: list[list[torch.Tensor]],
) -> list[torch.Tensor]:
    world_size = len(per_worker_grads)
    num_params = len(per_worker_grads[0])
    averaged = []
    for p in range(num_params):
        grad_sum = sum(per_worker_grads[w][p] for w in range(world_size))
        averaged.append(grad_sum / world_size)
    return averaged


def ddp_memory_per_gpu(
    num_params: int,
    mixed_precision: bool = True,
) -> dict[str, int]:
    param_bytes = 2 if mixed_precision else 4
    grad_bytes = param_bytes
    optimizer_bytes = 12  # fp32 master copy (4) + momentum (4) + variance (4)
    return {
        "parameters": param_bytes * num_params,
        "gradients": grad_bytes * num_params,
        "optimizer": optimizer_bytes * num_params,
        "total": (param_bytes + grad_bytes + optimizer_bytes) * num_params,
    }
