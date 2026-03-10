"""
Solutions for Exercise 27: Distributed Vocab Parallel Cross Entropy
"""

import torch
import torch.distributed as dist


def vocab_parallel_log_sum_exp(
    local_logits: torch.Tensor,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    local_max = local_logits.max(dim=-1).values
    global_max = local_max.clone()
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=group)

    local_exp_sum = (local_logits - global_max.unsqueeze(-1)).exp().sum(dim=-1)
    global_exp_sum = local_exp_sum.clone()
    dist.all_reduce(global_exp_sum, op=dist.ReduceOp.SUM, group=group)

    return global_max + global_exp_sum.log()


def vocab_parallel_target_logits(
    local_logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_start_index: int,
    shard_size: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    vocab_end_index = vocab_start_index + shard_size

    # Check which labels fall in this rank's shard
    in_shard = (labels >= vocab_start_index) & (labels < vocab_end_index)

    # Local indices (clamped to valid range for gather)
    local_indices = (labels - vocab_start_index).clamp(min=0, max=shard_size - 1)

    # Gather from local logits
    target = local_logits.gather(-1, local_indices.unsqueeze(-1)).squeeze(-1)

    # Zero out targets that don't belong to this shard
    target = target * in_shard.float()

    # All-reduce to broadcast the target logit from the correct rank
    dist.all_reduce(target, op=dist.ReduceOp.SUM, group=group)
    return target


def vocab_parallel_cross_entropy(
    local_logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_start_index: int,
    shard_size: int,
    group: dist.ProcessGroup,
    ignore_index: int = -100,
) -> torch.Tensor:
    lse = vocab_parallel_log_sum_exp(local_logits, group)
    target = vocab_parallel_target_logits(local_logits, labels, vocab_start_index, shard_size, group)

    loss_per_token = lse - target

    valid_mask = labels != ignore_index
    if valid_mask.any():
        return loss_per_token[valid_mask].mean()
    else:
        return torch.tensor(0.0, device=local_logits.device)
