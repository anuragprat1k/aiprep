"""
Solution 18: Tensor Parallelism
"""

import torch
import torch.nn.functional as F
from typing import Optional


def all_reduce_sum(shards):
    total = sum(shards)
    return [total.clone() for _ in shards]


def scatter(tensor, num_shards, dim=0):
    return list(torch.chunk(tensor, num_shards, dim=dim))


def gather(shards, dim=0):
    return torch.cat(shards, dim=dim)


def column_parallel_linear(x, weight_shards, bias_shards=None):
    outputs = []
    for i, w in enumerate(weight_shards):
        y = x @ w.T
        if bias_shards is not None:
            y = y + bias_shards[i]
        outputs.append(y)
    return outputs


def row_parallel_linear(x_shards, weight_shards, bias=None):
    partial_outputs = []
    for x_i, w_i in zip(x_shards, weight_shards):
        partial_outputs.append(x_i @ w_i.T)

    # All-reduce sum
    reduced = all_reduce_sum(partial_outputs)
    output = reduced[0]  # All are identical after all-reduce

    if bias is not None:
        output = output + bias
    return output


def parallel_mlp(x, w1_shards, b1_shards, w2_shards, b2):
    # Step 1: Column-parallel first linear
    hidden_shards = column_parallel_linear(x, w1_shards, b1_shards)

    # Step 2: GELU activation (per shard, no communication)
    hidden_shards = [F.gelu(h) for h in hidden_shards]

    # Step 3: Row-parallel second linear (includes all-reduce)
    output = row_parallel_linear(hidden_shards, w2_shards, bias=b2)

    return output
