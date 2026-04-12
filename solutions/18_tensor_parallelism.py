"""
Solution 18: Tensor Parallelism with real torch.distributed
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
    partial = x_shard @ weight_shard.T  # (..., out_features)
    dist.all_reduce(partial, op=dist.ReduceOp.SUM, group=group)
    if bias is not None:
        partial = partial + bias
    return partial


def parallel_mlp(
    x: torch.Tensor,
    w1_shard: torch.Tensor,
    b1_shard: Optional[torch.Tensor],
    w2_shard: torch.Tensor,
    b2: Optional[torch.Tensor],
    group: dist.ProcessGroup,
) -> torch.Tensor:
    h_shard = column_parallel_linear(x, w1_shard, b1_shard, group)
    h_shard = F.gelu(h_shard)
    return row_parallel_linear(h_shard, w2_shard, b2, group)
