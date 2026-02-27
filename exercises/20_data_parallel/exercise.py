"""
Exercise 20: Data Parallel Training (DDP)
==========================================

Implement the collective communication primitives and gradient synchronization
logic behind Distributed Data Parallel (DDP) training.

WHY data parallelism matters:
    The simplest way to scale training is to replicate the model on every GPU,
    split each mini-batch across GPUs, and average the gradients before each
    optimizer step. This is Distributed Data Parallel (DDP).

    Key operations:
        AllReduce  – every worker contributes a tensor; every worker receives
                     the element-wise SUM (or average) of all contributions.
        Broadcast  – one worker sends its tensor to all other workers.

    DDP training step:
        1. Broadcast initial model weights from rank 0 to all ranks.
        2. Each rank computes a forward+backward pass on its data shard.
        3. AllReduce on gradients (sum → divide by world_size to average).
        4. Every rank runs the optimizer with the now-identical gradients.

    Ring-AllReduce: In practice AllReduce is implemented as two ring passes
        (reduce-scatter then all-gather) so that each GPU's peak bandwidth
        usage is independent of world_size.  Here we simulate the *semantics*
        rather than the ring communication pattern.

    Memory cost of DDP (per GPU, mixed precision):
        parameters  : 2 bytes  (fp16 replica)
        gradients   : 2 bytes  (fp16)
        optimizer   : 12 bytes (fp32 master copy 4B + momentum 4B + variance 4B)
        ─────────────────────────────────────────────
        total       : 16 bytes / parameter (same on every GPU — no savings!)

Components you will implement:
    1. all_reduce             – simulate AllReduce collective (sum variant)
    2. broadcast              – copy one tensor to N workers
    3. ddp_sync_gradients     – average gradients across workers via AllReduce
    4. ddp_memory_per_gpu     – compute per-GPU memory cost of DDP

Dependencies: torch
"""

import torch


def all_reduce(shards: list[torch.Tensor]) -> list[torch.Tensor]:
    """Simulate an AllReduce collective (sum variant).

    Each worker contributes one tensor; every worker receives the
    element-wise sum of all contributions.

    In real systems (NCCL ring, tree) this is done without ever
    materialising the full sum on a single node.  Here, simulate the
    mathematical result: sum all shards and return a copy to every worker.

    Args:
        shards: List of tensors, one per worker.  All must have the same
                shape and dtype.

    Returns:
        List of tensors of the same length as `shards`.  Every tensor in the
        returned list equals the element-wise sum of all input shards.

    Example:
        >>> a = torch.tensor([1.0, 2.0])
        >>> b = torch.tensor([3.0, 4.0])
        >>> result = all_reduce([a, b])
        >>> result[0]
        tensor([4., 6.])
        >>> torch.equal(result[0], result[1])
        True
    """
    reduced = sum(shards)
    return [reduced.clone() for _ in range(len(shards))]


def broadcast(tensor: torch.Tensor, num_workers: int) -> list[torch.Tensor]:
    """Simulate a Broadcast collective.

    Copies `tensor` to every worker.  In DDP this is used once at startup
    to make all replicas start from identical weights.

    Args:
        tensor: The source tensor (owned by rank 0).
        num_workers: Total number of workers including rank 0.

    Returns:
        List of `num_workers` tensors, each equal to `tensor`.
        Each element is an independent copy (not a view).

    Example:
        >>> t = torch.tensor([1.0, 2.0, 3.0])
        >>> copies = broadcast(t, 3)
        >>> len(copies)
        3
        >>> all(torch.equal(c, t) for c in copies)
        True
    """
    return [tensor.clone() for _ in range(num_workers)]


def ddp_sync_gradients(
    per_worker_grads: list[list[torch.Tensor]],
) -> list[torch.Tensor]:
    """Average gradients across DDP workers via AllReduce.

    Each worker has computed gradients for every model parameter on its
    own data shard.  To make the optimizer step equivalent to a full-batch
    update, gradients must be averaged (AllReduce + divide by world_size).

    Steps:
        1. For each parameter index p, collect grad_p from every worker.
        2. Sum those tensors (AllReduce).
        3. Divide the sum by world_size to get the mean gradient.

    Args:
        per_worker_grads: Outer list has one entry per worker (world_size).
                          Inner list has one gradient tensor per model
                          parameter.  All workers must have the same number
                          of parameters and matching shapes.

    Returns:
        List of averaged gradient tensors, one per parameter.
        Length equals len(per_worker_grads[0]).

    Example:
        >>> g0 = [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]
        >>> g1 = [torch.tensor([3.0, 4.0]), torch.tensor([5.0])]
        >>> avg = ddp_sync_gradients([g0, g1])
        >>> avg[0]
        tensor([2., 3.])
        >>> avg[1]
        tensor([4.])
    """
    world_size = len(per_worker_grads)
    synced_grads = [sum(grads)/world_size for grads in zip(*per_worker_grads)]
    return synced_grads


def ddp_memory_per_gpu(
    num_params: int,
    mixed_precision: bool = True,
) -> dict[str, int]:
    """Calculate per-GPU memory usage (bytes) for DDP training.

    DDP replicates the full model on every GPU, so each GPU holds:
        - A fp16 (mixed-precision) or fp32 copy of the parameters.
        - A gradient buffer of the same dtype as the parameters.
        - fp32 optimizer states: master weights + momentum + variance.
          (AdamW keeps three fp32 copies: param, m, v = 12 bytes/param)

    With mixed_precision=True (standard practice):
        parameters  2 bytes/param  (fp16)
        gradients   2 bytes/param  (fp16)
        optimizer  12 bytes/param  (fp32 master + m + v)
        ─────────────────────────────────
        total      16 bytes/param

    With mixed_precision=False (full fp32 throughout):
        parameters  4 bytes/param
        gradients   4 bytes/param
        optimizer  12 bytes/param  (same fp32 optimizer states)
        ─────────────────────────────────
        total      20 bytes/param

    Args:
        num_params: Total number of model parameters.
        mixed_precision: If True, assume fp16 params/grads + fp32 optimizer
                         states.  If False, everything is fp32.

    Returns:
        Dict with keys 'parameters', 'gradients', 'optimizer', 'total',
        each mapping to the number of bytes on a single GPU.

    Example:
        >>> mem = ddp_memory_per_gpu(1_000_000, mixed_precision=True)
        >>> mem['total']
        16000000
        >>> mem['optimizer']
        12000000
    """
    if mixed_precision:
        paramsc, gradsc, optc = 2, 2, 12
    else:
        paramsc, gradsc, optc = 4, 4, 12
    
    return {
        'parameters': paramsc * num_params,
        'gradients': gradsc * num_params,
        'optimizer': optc * num_params,
        'total': num_params * (paramsc + gradsc + optc)
    }
    
