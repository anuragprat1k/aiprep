"""
Exercise 22: Pipeline Parallelism with real torch.distributed (send/recv)
==========================================================================

Implement a GPipe-style forward pipeline across `world_size` stages using
REAL torch.distributed point-to-point primitives on the gloo backend.

Model layout:
    The full model is a chain of `world_size` Linear stages, each preserving
    the feature dimension d:
        x -> stage_0(W_0, b_0) -> stage_1(W_1, b_1) -> ... -> stage_{N-1}

    Each rank owns ONE stage's weight + bias. Every rank calls the functions
    below with its own stage parameters.

Data flow (GPipe all-forward):
    Rank 0 gets the microbatch tensor directly. Every other rank dist.recv's
    its input from rank-1, runs its stage, and dist.send's the output to
    rank+1 — except the last rank, which returns the output tensor to its
    caller.

KEY GOTCHAS:
    - dist.send / dist.recv are BLOCKING. Every send on rank i must be
      matched by a recv on rank i+1 or the pipeline deadlocks.
    - dist.recv needs a PRE-ALLOCATED buffer of the correct shape. Since
      all stages here preserve the feature dim, the recv buffer has the
      same shape as the incoming microbatch.
    - Pass `group=group` as a keyword argument.

Dependencies: torch, torch.distributed
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


def pipeline_forward(
    microbatch: Optional[torch.Tensor],
    microbatch_shape: tuple[int, ...],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    rank: int,
    world_size: int,
    group: dist.ProcessGroup,
) -> Optional[torch.Tensor]:
    """Run ONE microbatch through THIS rank's pipeline stage.

    Behavior by rank:
        rank == 0           : use `microbatch` as input.
        0 < rank            : pre-allocate a buffer of `microbatch_shape`,
                              dist.recv from rank-1 into it.
        rank < world_size-1 : after computing, dist.send output to rank+1,
                              return None.
        rank == world_size-1: return the output tensor.

    Args:
        microbatch: On rank 0, the input tensor. Ignored on other ranks
            (may be None).
        microbatch_shape: Shape of a microbatch activation (same for all
            stages since each stage preserves the feature dim).
        weight: This rank's Linear weight, (d, d).
        bias: This rank's Linear bias, (d,), or None.
        rank: This rank (global).
        world_size: Number of stages.
        group: Process group.

    Returns:
        On the last rank: the output tensor of shape `microbatch_shape`.
        On all other ranks: None.
    """
    raise NotImplementedError()


def gpipe_run(
    microbatches: Optional[list[torch.Tensor]],
    microbatch_shape: tuple[int, ...],
    num_microbatches: int,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    rank: int,
    world_size: int,
    group: dist.ProcessGroup,
) -> Optional[torch.Tensor]:
    """Run all microbatches forward through the pipeline (GPipe order).

    Iterate over micro-batches 0..M-1. For each, call `pipeline_forward`
    with this rank's stage parameters. On the last rank, collect the
    per-microbatch outputs and concatenate along dim 0 to form the full
    batch output. On all other ranks, return None.

    Args:
        microbatches: On rank 0, list of input microbatches in order.
            Ignored on other ranks (may be None).
        microbatch_shape: Shape of one microbatch activation.
        num_microbatches: M.
        weight: This rank's Linear weight, (d, d).
        bias: This rank's Linear bias, (d,), or None.
        rank: This rank.
        world_size: Number of stages.
        group: Process group.

    Returns:
        On the last rank: concatenated output tensor of shape
            (M * microbatch_shape[0], *microbatch_shape[1:]).
        On all other ranks: None.
    """
    raise NotImplementedError()
