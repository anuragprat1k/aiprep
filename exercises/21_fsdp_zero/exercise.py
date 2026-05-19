"""
Exercise 21: FSDP / ZeRO-3 with real torch.distributed
========================================================

Implement an FSDP-style linear layer forward and backward using REAL
torch.distributed collectives on the gloo backend. Each rank owns 1/N
of the weight matrix; the full weight is materialized temporarily via
all_gather during forward, and the gradient for the weight is
reduce-scattered during backward so each rank keeps only its shard.

Weight sharding convention: along dim 0 (output features).
    full weight  : (out_features, in_features)
    this shard   : (out_features // N, in_features)

Forward:
    1. dist.all_gather the weight shards into a (N, out//N, in) buffer.
    2. Reshape to (out, in) to form the full weight.
    3. out = F.linear(x, full_weight, bias).

Backward:
    1. grad_input  = grad_output @ full_weight
    2. grad_weight_full = grad_output.T @ x            (each rank same shape
       as full weight since input shards are identical in this drill)
    3. Chunk grad_weight_full along dim 0 into N shards, reduce_scatter so
       rank i ends up with chunk i of the summed-across-ranks grad_weight.

KEY GOTCHAS (from exercises 24-27):
    - dist.all_gather needs a PRE-ALLOCATED output list.
    - dist.reduce_scatter needs a PRE-ALLOCATED output tensor AND
      `group=group` must be a keyword argument (the 3rd positional is `op`).

Dependencies: torch, torch.distributed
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
    """FSDP forward: all-gather weight shards, compute linear, return (out, full_weight).

    Args:
        x: Input, shape (..., in_features). Same on every rank.
        weight_shard: This rank's weight shard, (out_features // N, in_features).
        bias: Full bias, (out_features,), or None. Same on every rank.
        group: Process group.

    Returns:
        (output, full_weight):
            output: (..., out_features), same on every rank.
            full_weight: (out_features, in_features), the all-gathered weight
                (retained so the caller can use it in backward; real FSDP
                would free it as soon as the layer is done).
    """
    out_features, in_features = weight_shard.shape[0] * dist.get_world_size(group=group), x.shape[-1]
    weight = torch.zeros(out_features, in_features)
    dist.all_gather_into_tensor(weight, weight_shard, group=group)
    y = x @ weight.T
    if bias is not None:
        y += bias
    return y, weight


def fsdp_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    full_weight: torch.Tensor,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FSDP backward: compute grads, reduce-scatter grad_weight.

    Args:
        grad_output: Upstream gradient, (..., out_features).
        x: The forward input, (..., in_features).
        full_weight: The all-gathered weight from forward,
            (out_features, in_features).
        group: Process group.

    Returns:
        (grad_input, grad_weight_shard):
            grad_input: gradient w.r.t. x, same shape as x.
            grad_weight_shard: this rank's shard of the reduce-scattered
                grad_weight, shape (out_features // N, in_features).
    """
    grad_input = grad_output @ x
    grad_weight_full = 
