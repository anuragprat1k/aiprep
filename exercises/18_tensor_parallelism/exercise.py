"""
Exercise 18: Tensor Parallelism
================================

Implement Megatron-LM style tensor parallelism for distributing model layers
across multiple GPUs.

WHY Tensor Parallelism matters:
    When a single transformer layer is too large to fit on one GPU (e.g., a
    175B parameter model), we need to split individual layers across GPUs.
    Tensor parallelism (TP) does this by partitioning weight matrices along
    specific dimensions so that each GPU computes a portion of the result,
    then results are combined via all-reduce communication.

    Megatron-LM's key insight for the MLP block:
        - Column-parallel: Split the first linear's weights along the OUTPUT dim.
          Each GPU gets a shard of the output. No communication needed here.
        - Row-parallel: Split the second linear's weights along the INPUT dim.
          Each GPU computes a partial result, then all-reduce sums them.

    This gives a full MLP with only ONE all-reduce per forward pass (at the
    end of the row-parallel linear), which is communication-efficient.

    For attention, Q/K/V projections are column-parallel (split heads across
    GPUs) and the output projection is row-parallel.

Dependencies: torch
"""

import torch
from typing import Optional


def all_reduce_sum(shards: list[torch.Tensor]) -> list[torch.Tensor]:
    """Simulate an all-reduce sum across GPU shards.

    In real distributed training, all-reduce is a collective operation
    where each GPU ends up with the sum of all GPUs' tensors. Here we
    simulate it by summing all shards and returning copies.

    Args:
        shards: List of tensors (one per "GPU"), all same shape.

    Returns:
        List of tensors, each containing the sum of all input shards.
    """
    return [sum(shards) for _ in range(len(shards))]


def scatter(tensor: torch.Tensor, num_shards: int, dim: int = 0) -> list[torch.Tensor]:
    """Split a tensor into equal shards along a dimension.

    Args:
        tensor: Input tensor to split.
        num_shards: Number of shards to create.
        dim: Dimension along which to split.

    Returns:
        List of tensor shards.
    """
    # scattered = []
    # unit_sz = tensor.shape[dim] // num_shards
    # for _ in range(num_shards):
    #     scattered.appen(tensor[])
    return torch.chunk(tensor, chunks=num_shards, dim=dim)


def gather(shards: list[torch.Tensor], dim: int = 0) -> torch.Tensor:
    """Concatenate shards along a dimension (inverse of scatter).

    Args:
        shards: List of tensor shards.
        dim: Dimension along which to concatenate.

    Returns:
        Concatenated tensor.
    """
    return torch.cat(shards, dim=dim)


def column_parallel_linear(
    x: torch.Tensor,
    weight_shards: list[torch.Tensor],
    bias_shards: Optional[list[torch.Tensor]] = None,
) -> list[torch.Tensor]:
    """Column-parallel linear layer (split output dimension).

    The weight matrix W of shape (out_features, in_features) is split along
    the output dimension (rows): each GPU has W_i of shape
    (out_features // num_gpus, in_features).

    Each GPU computes: y_i = x @ W_i^T + b_i

    No communication is needed — each GPU just has a different slice of
    the output. The outputs are later consumed by a row-parallel layer.

    Args:
        x: Input tensor, shape (..., in_features). Same x on all "GPUs".
        weight_shards: List of weight shards, each shape
                      (out_features // N, in_features).
        bias_shards: Optional list of bias shards, each shape
                    (out_features // N,). Can be None for no bias.

    Returns:
        List of output shards, each shape (..., out_features // N).
    """
    output_shards = []
    for i, w in enumerate(weight_shards):
        out = x @ w.T
        if bias_shards is not None:
            out += bias_shards[i]
        output_shards.append(out)
    return output_shards 


def row_parallel_linear(
    x_shards: list[torch.Tensor],
    weight_shards: list[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Row-parallel linear layer (split input dimension) with all-reduce.

    The weight matrix W of shape (out_features, in_features) is split along
    the input dimension (columns): each GPU has W_i of shape
    (out_features, in_features // num_gpus).

    Each GPU computes a partial output: y_i = x_i @ W_i^T
    Then all-reduce sum gives the full output: y = sum(y_i)
    Finally add bias (only once, not per-shard).

    Args:
        x_shards: List of input shards, each shape (..., in_features // N).
                 Each shard is the output from a column-parallel layer on that GPU.
        weight_shards: List of weight shards, each shape
                      (out_features, in_features // N).
        bias: Optional bias, shape (out_features,). Added AFTER all-reduce.

    Returns:
        Output tensor, shape (..., out_features). This is the final result
        after all-reduce, same on all "GPUs".
    """
    output_shards = []
    for i, w in enumerate(weight_shards):
        out = x_shards[i] @ w.T
        output_shards.append(out)
    output_shards = all_reduce_sum(output_shards)
    if bias is not None:
        output_shards = [o+bias for o in output_shards]
    return output_shards[0]

def parallel_mlp(
    x: torch.Tensor,
    w1_shards: list[torch.Tensor],
    b1_shards: list[torch.Tensor],
    w2_shards: list[torch.Tensor],
    b2: torch.Tensor,
) -> torch.Tensor:
    """Full Megatron-LM parallel MLP block.

    Architecture:
        1. Column-parallel first linear: split output dim
           y_shards = [x @ W1_i^T + b1_i for each GPU]
        2. GELU activation (applied independently per shard)
           y_shards = [gelu(y_i) for each GPU]
        3. Row-parallel second linear: split input dim + all-reduce
           output = all_reduce(sum([y_i @ W2_i^T])) + b2

    This requires only ONE all-reduce communication for the full MLP,
    which is the key efficiency win of Megatron-LM's design.

    Args:
        x: Input tensor, shape (..., d_model).
        w1_shards: First linear weight shards, each (d_ff // N, d_model).
        b1_shards: First linear bias shards, each (d_ff // N,).
        w2_shards: Second linear weight shards, each (d_model, d_ff // N).
        b2: Second linear bias, shape (d_model,). Applied after all-reduce.

    Returns:
        Output tensor, shape (..., d_model).
    """
    y_shards = column_parallel_linear(x=x, weight_shards=w1_shards, bias_shards=b1_shards)
    y_shards = [torch.nn.functional.gelu(y) for y in y_shards]
    output = row_parallel_linear(x_shards=y_shards, weight_shards=w2_shards, bias=b2)
    return output
