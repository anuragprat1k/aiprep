"""
Solutions for Exercise 26: Distributed Mesh & Loss
"""

from __future__ import annotations

import dataclasses
import typing

import torch
import torch.distributed as dist
from torch.nn import functional as F


@dataclasses.dataclass(frozen=True)
class LossResult:
    loss: torch.Tensor
    accuracy: torch.Tensor
    tokens_per_sequence: torch.Tensor


def create_mesh_groups(
    rank: int,
    world_size: int,
    dp_size: int,
    cp_size: int,
) -> tuple[dist.ProcessGroup, dist.ProcessGroup, int, int]:
    dp_rank = rank // cp_size
    cp_rank = rank % cp_size

    # Create ALL CP groups (collective — every rank must participate)
    cp_groups: list[dist.ProcessGroup] = []
    for dp_idx in range(dp_size):
        cp_ranks = list(range(dp_idx * cp_size, (dp_idx + 1) * cp_size))
        g = dist.new_group(cp_ranks)
        cp_groups.append(typing.cast(dist.ProcessGroup, g))

    # Create ALL DP groups (collective)
    dp_groups: list[dist.ProcessGroup] = []
    for cp_idx in range(cp_size):
        dp_ranks = list(range(cp_idx, world_size, cp_size))
        g = dist.new_group(dp_ranks)
        dp_groups.append(typing.cast(dist.ProcessGroup, g))

    cp_group = cp_groups[dp_rank]
    dp_group = dp_groups[cp_rank]

    return dp_group, cp_group, dp_rank, cp_rank


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
    dp_group: dist.ProcessGroup,
    cp_group: dist.ProcessGroup,
) -> LossResult:
    # logits: (batch, local_seq_len, vocab_size)
    # labels: (batch, local_seq_len)
    batch_size = logits.shape[0]

    # Per-token cross-entropy (no reduction)
    per_token_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).reshape(batch_size, -1)

    # Mask for valid tokens
    valid_mask = (labels != ignore_index).float()

    # Local sums
    local_loss_sum = (per_token_loss * valid_mask).sum()
    local_correct = ((logits.argmax(dim=-1) == labels).float() * valid_mask).sum()
    local_valid_count = valid_mask.sum()

    # All-reduce across CP (full sequence)
    loss_sum = local_loss_sum.clone()
    correct_sum = local_correct.clone()
    valid_count = local_valid_count.clone()

    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM, group=cp_group)
    dist.all_reduce(correct_sum, op=dist.ReduceOp.SUM, group=cp_group)
    dist.all_reduce(valid_count, op=dist.ReduceOp.SUM, group=cp_group)

    # All-reduce across DP (average across data replicas)
    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM, group=dp_group)
    dist.all_reduce(correct_sum, op=dist.ReduceOp.SUM, group=dp_group)
    dist.all_reduce(valid_count, op=dist.ReduceOp.SUM, group=dp_group)

    # Compute metrics
    loss = loss_sum / valid_count
    accuracy = correct_sum / valid_count

    # tokens_per_sequence: total valid tokens / total sequences across DP
    dp_size = dist.get_world_size(dp_group)
    total_sequences = torch.tensor(batch_size * dp_size, dtype=torch.float32)
    tokens_per_sequence = valid_count / total_sequences

    return LossResult(
        loss=loss,
        accuracy=accuracy,
        tokens_per_sequence=tokens_per_sequence,
    )
