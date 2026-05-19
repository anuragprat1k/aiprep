"""
Exercise 18: Tensor Parallelism (Megatron-LM MLP) with real torch.distributed
==============================================================================

Implement Megatron-LM's column-parallel + row-parallel MLP using REAL
torch.distributed collectives on the gloo backend. Each worker process owns
one shard of each weight matrix; the functions below operate on THIS rank's
shards only — world size and rank are implicit via the `group`.

Megatron-LM's key insight for the MLP block:
    - Column-parallel: split first linear along OUTPUT dim (rows of W).
      No communication needed — each rank keeps its own output slice.
    - Row-parallel: split second linear along INPUT dim (columns of W).
      Each rank computes a partial result; ONE all-reduce sums them.

Full MLP = one all-reduce per forward pass.

KEY GOTCHAS (from exercises 24-27):
    - dist.all_reduce is IN-PLACE. Clone first if you need the original.
    - Pass `group=group` as a keyword argument.

Dependencies: torch, torch.distributed
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


def column_parallel_linear(
    x: torch.Tensor,
    weight_shard: torch.Tensor,
    bias_shard: Optional[torch.Tensor],
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Column-parallel linear for THIS rank.

    The full weight W has shape (out_features, in_features) and is sharded
    along dim 0 (output dim). This rank holds `weight_shard` of shape
    (out_features // N, in_features).

    No communication is required — this rank simply computes its slice of
    the output.

    Args:
        x: Input tensor, shape (..., in_features). Same on every rank.
        weight_shard: This rank's weight shard, (out_features // N, in_features).
        bias_shard: This rank's bias shard, (out_features // N,) or None.
        group: Process group (unused here, but present for signature symmetry).

    Returns:
        This rank's output shard, shape (..., out_features // N).
    """
    y = x @ weight_shard.T 
    if bias_shard is not None:
        y = y + bias_shard
    return y


def row_parallel_linear(
    x_shard: torch.Tensor,
    weight_shard: torch.Tensor,
    bias: Optional[torch.Tensor],
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Row-parallel linear for THIS rank with all-reduce.

    The full weight W has shape (out_features, in_features) and is sharded
    along dim 1 (input dim). This rank holds `weight_shard` of shape
    (out_features, in_features // N).

    Each rank computes a partial output. One all-reduce SUM combines them.
    Bias (if any) is added exactly once, AFTER the reduction.

    Args:
        x_shard: This rank's input shard, (..., in_features // N). Comes from
            the preceding column-parallel layer.
        weight_shard: This rank's weight shard, (out_features, in_features // N).
        bias: Full bias, (out_features,), or None. Same tensor on every rank.
        group: Process group to all-reduce over.

    Returns:
        Output tensor, shape (..., out_features). Identical on every rank.
    """
    output = x_shard @ weight_shard.T 
    dist.all_reduce(output, group=group)
    if bias is not None:
        output = output + bias
    return output


def parallel_mlp(
    x: torch.Tensor,
    w1_shard: torch.Tensor,
    b1_shard: Optional[torch.Tensor],
    w2_shard: torch.Tensor,
    b2: Optional[torch.Tensor],
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Full Megatron-LM MLP for THIS rank.

    Layout:
        y_shard = GELU(column_parallel_linear(x, w1_shard, b1_shard))
        out     = row_parallel_linear(y_shard, w2_shard, b2)   # all-reduce

    Args:
        x: Input, shape (..., d_model). Same on every rank.
        w1_shard: First linear weight shard, (d_ff // N, d_model).
        b1_shard: First linear bias shard, (d_ff // N,) or None.
        w2_shard: Second linear weight shard, (d_model, d_ff // N).
        b2: Second linear bias, (d_model,) or None. Added once, post-reduce.
        group: Process group.

    Returns:
        Output tensor, shape (..., d_model). Identical on every rank.
    """
    y_shard = F.gelu(column_parallel_linear(x, w1_shard, b1_shard, group))
    return row_parallel_linear(y_shard, w2_shard, b2, group)
