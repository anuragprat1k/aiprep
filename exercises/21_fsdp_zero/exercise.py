"""
Exercise 21: Fully Sharded Data Parallel (FSDP) and ZeRO Optimizer
====================================================================

Implement ReduceScatter, the ZeRO memory model, and a simulated FSDP
forward/backward pass with on-the-fly weight reconstruction.

WHY FSDP / ZeRO matters:
    DDP wastes memory by keeping a full model replica on every GPU.
    The ZeRO paper (Rajbhandari et al., 2020) eliminates this redundancy:

        ZeRO-1: Shard optimizer states   → 4x memory reduction vs DDP baseline
        ZeRO-2: + Shard gradients        → 8x memory reduction
        ZeRO-3: + Shard parameters       → linear reduction with world_size

    PyTorch FSDP implements ZeRO-3: each GPU owns 1/N of every weight tensor.
    Before computing a layer, FSDP all-gathers the full weights from all GPUs.
    After the layer, the gathered weights are discarded to reclaim memory.
    During backward, gradients are reduce-scattered so each GPU accumulates
    only its own shard's gradient, ready for the (sharded) optimizer step.

Key new collective — ReduceScatter:
    Unlike AllReduce (sum → full copy to every GPU), ReduceScatter:
        1. Sums contributions from all GPUs (reduce).
        2. Distributes a DIFFERENT shard of the result to each GPU (scatter).
    Communication volume is the same as AllReduce, but each GPU only keeps
    1/world_size of the output — a crucial memory saving for gradients.

    AllGather is the inverse: each GPU contributes a shard, every GPU
    receives the concatenation of all shards.

    Memory cost of FSDP/ZeRO-3 (per GPU, mixed precision):
        parameters  2/N bytes/param  (fp16 shard)
        gradients   2/N bytes/param  (fp16 shard, reduce-scattered)
        optimizer  12/N bytes/param  (fp32 states for the shard only)
        peak fwd   2 bytes/param     (temporarily all-gathered during fwd)

Components you will implement:
    1. reduce_scatter         – reduce-scatter collective
    2. all_gather             – all-gather collective (inverse of reduce_scatter)
    3. zero_memory_per_gpu    – per-GPU memory for ZeRO stages 0-3
    4. fsdp_forward           – forward pass with all-gather and weight discard
    5. fsdp_backward          – backward pass with reduce-scatter on grad_weight

References:
    ZeRO: https://arxiv.org/abs/1910.02054
    FSDP: https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/

Dependencies: torch
"""

from typing import Optional

import torch


def reduce_scatter(
    shards: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Simulate a ReduceScatter collective.

    Each of the N workers contributes a tensor of the same shape.
    The operation:
        1. Element-wise sums all N input tensors (reduce).
        2. Splits the summed tensor evenly along dimension 0 into N chunks.
        3. Gives chunk i to worker i (scatter).

    Constraint: shards[i].shape[0] must be divisible by len(shards).

    Args:
        shards: List of N tensors, all with the same shape.
                shards[0].shape[0] must be divisible by N.

    Returns:
        List of N tensors.  Worker i receives the i-th contiguous chunk
        (along dim 0) of the element-wise sum.  Each output tensor has
        shape (shards[0].shape[0] // N, *shards[0].shape[1:]).

    Example:
        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        >>> result = reduce_scatter([a, b])
        >>> result[0]   # chunk 0 of (a + b)
        tensor([[6., 8.]])
        >>> result[1]   # chunk 1 of (a + b)
        tensor([[10., 12.]])
    """
    assert shards[0].shape[0] % len(shards) == 0, "shards must be divisible by num workers for scatter"
    reduced = sum(shards)
    return list(torch.chunk(reduced, chunks = len(shards), dim = 0))


def all_gather(
    shards: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Simulate an AllGather collective (inverse of reduce_scatter).

    Each of the N workers contributes a shard.  Every worker receives
    the concatenation of all shards along dimension 0.

    Args:
        shards: List of N tensors with the same shape (the per-GPU shards).

    Returns:
        List of N tensors, each equal to torch.cat(shards, dim=0).
        Each element is an independent copy.

    Example:
        >>> s0 = torch.tensor([[1.0, 2.0]])
        >>> s1 = torch.tensor([[3.0, 4.0]])
        >>> result = all_gather([s0, s1])
        >>> result[0]
        tensor([[1., 2.],
                [3., 4.]])
        >>> torch.equal(result[0], result[1])
        True
    """
    return [torch.cat(shards, dim=0) for _ in range(len(shards))]


def zero_memory_per_gpu(
    num_params: int,
    world_size: int,
    mixed_precision: bool = True,
) -> dict[str, float]:
    """Calculate per-GPU memory (bytes) for each ZeRO optimisation stage.

    All values assume mixed_precision=True by default (fp16 params/grads,
    fp32 optimizer states).  The bytes per parameter are:
        fp16 param    : 2 bytes
        fp16 gradient : 2 bytes
        fp32 optimizer: 12 bytes  (master weights 4B + momentum 4B + variance 4B)

    With mixed_precision=False everything is fp32:
        fp32 param    : 4 bytes
        fp32 gradient : 4 bytes
        fp32 optimizer: 12 bytes

    ZeRO stages shard across world_size GPUs:
        baseline (DDP)  : full params + full grads + full optimizer states
        ZeRO-1          : full params + full grads + sharded optimizer states
        ZeRO-2          : full params + sharded grads + sharded optimizer states
        ZeRO-3 (FSDP)   : sharded params + sharded grads + sharded optimizer states

    Args:
        num_params: Total number of model parameters.
        world_size: Number of GPUs (N).
        mixed_precision: Whether to use fp16 params/grads (True) or fp32 (False).

    Returns:
        Dict with keys 'baseline', 'zero1', 'zero2', 'zero3'.
        Each value is the total memory in bytes on one GPU.

    Example:
        >>> mem = zero_memory_per_gpu(1_000_000, world_size=8)
        >>> mem['baseline'] == mem['zero1'] * 8 / (8 - 6)  # not exact, illustrative
        False
        >>> mem['zero3'] < mem['zero2'] < mem['zero1'] < mem['baseline']
        True
    """
    param_sz, grad_sz, optim_sz = 2 if mixed_precision else 4, 2 if mixed_precision else 4, 12
    baseline = num_params * (param_sz + grad_sz + optim_sz) 
    # sharded optim_sz across world_size
    zero1 = num_params * (param_sz + grad_sz + optim_sz / world_size )
    # zero1 + sharded grad_sz
    zero2 = num_params * (param_sz + (grad_sz + optim_sz) / world_size)
    zero3 = baseline / world_size
    return {
        'baseline' : baseline,
        'zero1': zero1,
        'zero2': zero2,
        'zero3': zero3,
    }


def fsdp_forward(
    x: torch.Tensor,
    weight_shards: list[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate an FSDP linear forward pass.

    FSDP forward for a single linear layer:
        1. All-gather the weight shards to reconstruct the full weight matrix.
        2. Compute the linear transformation: output = x @ W^T + bias.
        3. Return the output AND the reconstructed weight (needed for backward).
           In real FSDP, the gathered weight would be freed after the layer
           unless gradient checkpointing is disabled.

    The weight matrix W has shape (out_features, in_features) and is sharded
    along the output (row) dimension: each shard has shape
    (out_features // N, in_features).

    Args:
        x: Input tensor, shape (..., in_features).
        weight_shards: List of N weight shards, each shape
                       (out_features // N, in_features).
        bias: Optional bias, shape (out_features,).

    Returns:
        A tuple of:
        - output: Result of the linear layer, shape (..., out_features).
        - weight: The all-gathered (full) weight matrix, shape
                  (out_features, in_features). Retained for backward.

    Example:
        >>> x = torch.ones(2, 4)
        >>> w0 = torch.ones(2, 4)   # shard 0 of a (4, 4) weight
        >>> w1 = torch.ones(2, 4)   # shard 1
        >>> out, w = fsdp_forward(x, [w0, w1])
        >>> out.shape
        torch.Size([2, 4])
    """
    w = all_gather(weight_shards)
    output = x @ w[0].T
    if bias is not None:
        # b = all_gather(bias)
        output += bias
    return output, w[0]


def fsdp_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    world_size: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Simulate an FSDP linear backward pass with reduce-scatter on grad_weight.

    FSDP backward for a single linear layer:
        1. Compute grad_input  = grad_output @ weight         (shape: same as x)
        2. Compute grad_weight = grad_output^T @ x            (shape: same as weight)
        3. ReduceScatter grad_weight across world_size workers so each worker
           holds only its own gradient shard (1/N of grad_weight along dim 0).

    Note: in this simulation we compute the single-GPU gradients and then
    apply the reduce-scatter semantics (summing N identical contributions
    is equivalent to multiplying by world_size, then scatter).  In real
    distributed training each GPU has different data so each grad_weight
    differs; here we mimic the collective structure.

    Args:
        grad_output: Upstream gradient, shape (..., out_features).
        x: The input that was used in the forward pass, shape (..., in_features).
        weight: The full (all-gathered) weight matrix, shape
                (out_features, in_features).
        world_size: Number of GPUs (N).  Determines how grad_weight is sharded.

    Returns:
        A tuple of:
        - grad_input: Gradient w.r.t. the input x, shape same as x.
        - grad_weight_shards: List of world_size gradient shards.  Shard i
          has shape (out_features // world_size, in_features).  In a real
          system, GPU i would receive only its own shard.

    Example:
        >>> grad_out = torch.ones(2, 4)
        >>> x = torch.ones(2, 3)
        >>> w = torch.ones(4, 3)
        >>> grad_in, gw_shards = fsdp_backward(grad_out, x, w, world_size=2)
        >>> grad_in.shape
        torch.Size([2, 3])
        >>> len(gw_shards)
        2
        >>> gw_shards[0].shape
        torch.Size([2, 3])
    """
    grad_input = grad_output @ weight
    grad_w = grad_output.T @ x
    # rs = reduce_scatter([grad_w] * world_size)
    grad_weight_shards = list(torch.chunk(grad_w, world_size, dim=0))
    return grad_input, grad_weight_shards
