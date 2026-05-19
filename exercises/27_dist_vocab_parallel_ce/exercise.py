"""
Exercise 27: Distributed Vocab Parallel Cross Entropy
======================================================

Upgrade exercise 23's vocab-parallel cross-entropy to use real torch.distributed
instead of mock list-of-shards. Each rank holds logits for a contiguous slice
of the vocabulary and coordinates via dist.all_reduce.

KEY DIFFERENCE from Exercise 23:
    Exercise 23: receives all shards as a list[Tensor], simulates distributed ops
    Exercise 27: each rank has ONE local tensor + uses dist.all_reduce for coordination

The math is the same:
    cross_entropy = log_sum_exp(logits) - target_logit

But the API usage is completely different — you must think per-rank.

Dependencies: torch, torch.distributed
"""

import torch
import torch.distributed as dist


def vocab_parallel_log_sum_exp(
    local_logits: torch.Tensor,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Compute log-sum-exp across vocab-parallel shards using dist.all_reduce.

    Each rank holds logits for vocab_start:vocab_start+shard_size. Together
    all ranks cover the full vocabulary.

    Algorithm (per rank):
        1. local_max = local_logits.max(dim=-1).values
        2. global_max = all_reduce(local_max, op=MAX)   # in-place!
        3. local_exp_sum = (local_logits - global_max.unsqueeze(-1)).exp().sum(dim=-1)
        4. global_exp_sum = all_reduce(local_exp_sum, op=SUM)  # in-place!
        5. return global_max + log(global_exp_sum)

    Args:
        local_logits: This rank's logit shard, shape (batch_seq, shard_vocab_size).
        group: Process group spanning all vocab-parallel ranks.

    Returns:
        log-sum-exp values, shape (batch_seq,). Same on every rank.
    
    log sum exp 
    local_logs = B, S, V
    """
    logits_max = local_logits.max(dim=-1, keepdim=True).values
    dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=group)
    shifted = local_logits - logits_max
    local_sum = shifted.exp().sum(dim=-1, keepdim=True)
    dist.all_reduce(local_sum, group=group)
    return (logits_max + local_sum.log()).squeeze(-1)


def vocab_parallel_target_logits(
    local_logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_start_index: int,
    shard_size: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Extract target logits from the correct rank using dist.all_reduce.

    Each rank checks if its shard contains the target token. If so, it extracts
    the logit; otherwise it contributes 0. Then all_reduce(SUM) broadcasts
    the target logit to all ranks.

    Args:
        local_logits: This rank's logit shard, shape (batch_seq, shard_vocab_size).
        labels: Target token ids, shape (batch_seq,). Values in [0, full_vocab_size).
        vocab_start_index: Starting vocab index for this rank's shard.
        shard_size: Number of vocab entries in this rank's shard.
        group: Process group.

    Returns:
        Target logit values, shape (batch_seq,). Same on every rank.
    """
    in_shard = (labels >= vocab_start_index) & (labels < vocab_start_index+shard_size) # only look for these 
    local_indices = (labels - vocab_start_index).clamp(min=0, max=shard_size-1)
    target_logits = local_logits.gather(dim=-1, index=local_indices.unsqueeze(-1)).squeeze(-1)
    target_logits = target_logits * in_shard 
    dist.all_reduce(target_logits, op=dist.ReduceOp.SUM, group=group)
    return target_logits


def vocab_parallel_cross_entropy(
    local_logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_start_index: int,
    shard_size: int,
    group: dist.ProcessGroup,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute cross-entropy loss with vocab-parallel logits using real dist ops.

    Composes vocab_parallel_log_sum_exp and vocab_parallel_target_logits:
        loss_per_token = lse - target_logit
    Then masks out ignore_index tokens and returns mean over valid tokens.

    Args:
        local_logits: This rank's logit shard, shape (batch_seq, shard_vocab_size).
        labels: Target token ids, shape (batch_seq,).
        vocab_start_index: Starting vocab index for this rank's shard.
        shard_size: Number of vocab entries in this rank's shard.
        group: Process group.
        ignore_index: Label value to ignore. Default: -100.

    Returns:
        Scalar loss tensor (mean over valid tokens). Same on every rank.

        ce = - sum log p, where p = e^(x-c)/sume^(x-c), logp = x-c - log sum exp (x-c)
    """
    lse = vocab_parallel_log_sum_exp(local_logits, group=group)
    target_logits = vocab_parallel_target_logits(local_logits, labels, vocab_start_index, shard_size, group) # B
    mask = labels != ignore_index
    loss_per_token = lse - target_logits
    if mask.any():
        return loss_per_token[mask].mean()
    else:
        return torch.tensor(0.0, device=local_logits.device)
