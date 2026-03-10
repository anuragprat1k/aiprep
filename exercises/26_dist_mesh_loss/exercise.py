"""
Exercise 26: Distributed Mesh & Loss — DP×CP Process Groups + Cross-Entropy
=============================================================================

Drill multi-dimensional process group creation and distributed loss computation
across a DP×CP mesh, using real torch.distributed.

KEY CONCEPTS:
    - dist.new_group() is a COLLECTIVE operation: every rank in WORLD must call
      it for every group, even groups they don't belong to.
    - In a DP×CP mesh with world_size = dp_size * cp_size:
        - rank = dp_rank * cp_size + cp_rank
        - CP group: ranks that share the same dp_rank (same data, split sequence)
        - DP group: ranks that share the same cp_rank (different data, same position)
    - Loss must be reduced across both CP (to get full-sequence loss) and DP
      (to average across data-parallel replicas).

Dependencies: torch, torch.distributed
"""

from __future__ import annotations

import dataclasses
import typing

import torch
import torch.distributed as dist


@dataclasses.dataclass(frozen=True)
class LossResult:
    """Result of distributed loss computation.

    All fields are scalar tensors, identical on every rank in the mesh.

    Attributes:
        loss: Mean cross-entropy loss across all non-ignored tokens globally.
        accuracy: Fraction of correct top-1 predictions among non-ignored tokens.
        tokens_per_sequence: Average number of non-ignored tokens per sequence.
    """
    loss: torch.Tensor
    accuracy: torch.Tensor
    tokens_per_sequence: torch.Tensor


def create_mesh_groups(
    rank: int,
    world_size: int,
    dp_size: int,
    cp_size: int,
) -> tuple[dist.ProcessGroup, dist.ProcessGroup, int, int]:
    """Create DP and CP process groups for a 2D mesh.

    The mesh layout is:
        global_rank = dp_rank * cp_size + cp_rank

    CRITICAL: dist.new_group() is collective — ALL ranks must call it for
    EVERY group, in the same order. You cannot skip creating groups that
    this rank doesn't belong to.

    Args:
        rank: This process's global rank.
        world_size: Total number of processes (must equal dp_size * cp_size).
        dp_size: Number of data-parallel replicas.
        cp_size: Number of context-parallel shards.

    Returns:
        Tuple of (dp_group, cp_group, dp_rank, cp_rank) where:
            - dp_group: Process group for this rank's DP peers
            - cp_group: Process group for this rank's CP peers
            - dp_rank: This rank's position in the DP dimension
            - cp_rank: This rank's position in the CP dimension
    """
    raise NotImplementedError("TODO: create all groups (collective!), return this rank's groups")


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
    dp_group: dist.ProcessGroup,
    cp_group: dist.ProcessGroup,
) -> LossResult:
    """Compute globally-consistent cross-entropy loss across a DP×CP mesh.

    The sequence is sharded across CP ranks. The vocab dimension is NOT sharded.
    Each DP rank has different data.

    Steps:
        1. Compute local per-token cross-entropy: F.cross_entropy(reduction='none')
        2. Mask out ignored tokens
        3. Sum local loss and count local valid tokens
        4. All-reduce sums across CP group (to get full-sequence totals)
        5. All-reduce sums across DP group (to average across data replicas)
        6. Compute mean loss = total_loss / total_tokens
        7. Similarly for accuracy and tokens_per_sequence

    Args:
        logits: Local logits, shape (batch, local_seq_len, vocab_size).
        labels: Local labels, shape (batch, local_seq_len).
        ignore_index: Label value to ignore.
        dp_group: Data-parallel process group.
        cp_group: Context-parallel process group.

    Returns:
        LossResult with globally-consistent loss, accuracy, tokens_per_sequence.
    """
    raise NotImplementedError("TODO: implement distributed loss computation")
