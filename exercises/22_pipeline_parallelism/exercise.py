"""
Exercise 22: Pipeline Parallelism
===================================

Implement layer assignment, scheduling, and efficiency analysis for pipeline
parallel training as used in GPipe and Megatron-LM.

WHY pipeline parallelism matters:
    When a single model layer is too large for one GPU (or when a deep model
    needs to be split for memory reasons), pipeline parallelism distributes
    consecutive *layers* across GPUs.  Each GPU owns a "stage":

        GPU 0: layers  0 ..  L/P-1   (stage 0)
        GPU 1: layers  L/P .. 2L/P-1 (stage 1)
        ...
        GPU P-1: last L/P layers     (stage P-1)

    Inputs flow forward through stages like an assembly line.  The challenge
    is keeping all GPUs busy (high utilisation) despite the sequential
    dependency between stages.

Pipeline bubble:
    With a single batch, stage 0 is idle during stage 1's computation and vice
    versa — one GPU works at a time!  GPipe solves this by splitting the
    mini-batch into M micro-batches, pipelining them through the stages.

    The "pipeline bubble" is the fraction of time stages sit idle during the
    start-up and drain phases:

        bubble_fraction = (P - 1) / (P - 1 + M)

    where P = number of pipeline stages, M = number of micro-batches.
    As M → ∞, bubble → 0.  The rule of thumb is M ≥ 4P.

GPipe schedule (all-forward then all-backward):
    Clock cycles (each unit = one micro-batch through one stage):
        Forward:  run all M micro-batches forward through all P stages.
        Backward: run all M micro-batches backward through all P stages
                  (in reverse layer order).
    Total forward clocks : P + M - 1
    Total clocks (fwd+bwd): 2*(P + M - 1)  ← both fwd and bwd have the bubble

1F1B schedule (interleaved, used in Megatron-LM):
    After the pipeline is filled, alternate between one Forward and one
    Backward micro-batch.  This halves the activation memory compared to
    GPipe (only M/P micro-batches' activations need to be held at steady state)
    while keeping the same bubble fraction.

Components you will implement:
    1. assign_layers_to_stages    – partition layers across stages
    2. gpipe_bubble_fraction      – compute pipeline idle time
    3. gpipe_clock_cycles         – total clock cycles for GPipe schedule
    4. gpipe_schedule             – generate the ordered work sequence
    5. peak_pipeline_activations  – peak activation memory in a pipeline stage

References:
    GPipe: https://arxiv.org/abs/1811.06965
    Megatron-LM: https://arxiv.org/abs/1909.08053

Dependencies: torch
"""

import torch


def assign_layers_to_stages(
    num_layers: int,
    num_stages: int,
) -> list[list[int]]:
    """Partition transformer layers evenly across pipeline stages.

    Assign layer indices [0, num_layers) to `num_stages` stages as evenly
    as possible.  When num_layers is not divisible by num_stages, distribute
    the remainder one extra layer at a time to the first stages.

    Args:
        num_layers: Total number of transformer layers.
        num_stages: Number of pipeline stages (GPUs).

    Returns:
        List of `num_stages` sublists.  stages[i] contains the layer indices
        assigned to stage i.  Indices are consecutive and non-overlapping;
        every index in [0, num_layers) appears exactly once.

    Example:
        >>> assign_layers_to_stages(8, 4)
        [[0, 1], [2, 3], [4, 5], [6, 7]]
        >>> assign_layers_to_stages(10, 4)
        [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9]]
    """
    min_per_stage = num_layers // num_stages
    extra = num_layers % num_stages
    assigned = []
    layer_idx = 0
    for _ in range(num_stages):
        stage = []
        for _ in range(min_per_stage):
            stage.append(layer_idx)
            layer_idx += 1
        if extra > 0:
            stage.append(layer_idx)
            layer_idx += 1
            extra -= 1
        assigned.append(stage)
    return assigned

def gpipe_bubble_fraction(num_stages: int, num_microbatches: int) -> float:
    """Compute the pipeline bubble fraction for the GPipe schedule.

    The bubble fraction is the proportion of total clock cycles during which
    at least one stage is idle due to pipeline startup or drain:

        bubble = (P - 1) / (P - 1 + M)

    where P = num_stages and M = num_microbatches.

    This formula applies to both the forward and backward passes in GPipe
    (each has the same bubble).

    Args:
        num_stages: Number of pipeline stages P (>= 1).
        num_microbatches: Number of micro-batches M (>= 1).

    Returns:
        Bubble fraction as a float in [0, 1).

    Example:
        >>> gpipe_bubble_fraction(4, 4)   # 3/(3+4) ≈ 0.4286
        0.42857142857142855
        >>> gpipe_bubble_fraction(1, 10)  # no bubble with 1 stage
        0.0
        >>> gpipe_bubble_fraction(4, 16)  # 3/(3+16) ≈ 0.1579
        0.15789473684210525
    """
    return (num_stages - 1) / (num_stages - 1 + num_microbatches)


def gpipe_clock_cycles(num_stages: int, num_microbatches: int) -> int:
    """Compute total clock cycles for a complete GPipe forward+backward pass.

    In the GPipe schedule each micro-batch flows through all P stages in the
    forward direction, then through all P stages in the backward direction.
    With pipelining, the total clock cycles needed are:

        forward  clocks : P + M - 1
        backward clocks : P + M - 1
        total           : 2 * (P + M - 1)

    One "clock cycle" = time to process one micro-batch through one stage.

    Args:
        num_stages: Number of pipeline stages P.
        num_microbatches: Number of micro-batches M.

    Returns:
        Total number of clock cycles (integer).

    Example:
        >>> gpipe_clock_cycles(4, 4)   # 2*(4+4-1) = 14
        14
        >>> gpipe_clock_cycles(1, 8)   # 2*(1+8-1) = 16
        16
    """
    return 2 * (num_stages + num_microbatches - 1)


def gpipe_schedule(
    num_stages: int,
    num_microbatches: int,
) -> list[tuple[int, int, str]]:
    """Generate the ordered sequence of work units in a GPipe schedule.

    Returns a flat list of (stage_id, microbatch_id, phase) tuples that
    describes, in execution order, every forward and backward computation.

    GPipe schedule structure:
        Phase 1 — FORWARD:  all M micro-batches flow forward through all
                            P stages.  Process micro-batches in order 0..M-1;
                            within each micro-batch, stages execute 0..P-1.
        Phase 2 — BACKWARD: all M micro-batches flow backward through all
                            P stages.  Process micro-batches in order 0..M-1;
                            within each micro-batch, stages execute P-1..0.

    Note: This is the *logical* schedule (the order each unit of work must
    complete), not a timestamp schedule showing parallel execution.

    Args:
        num_stages: Number of pipeline stages P.
        num_microbatches: Number of micro-batches M.

    Returns:
        List of (stage_id, microbatch_id, phase) tuples where
        phase is 'F' for forward or 'B' for backward.
        Total length: 2 * P * M.

    Example:
        >>> gpipe_schedule(2, 2)
        [(0, 0, 'F'), (1, 0, 'F'), (0, 1, 'F'), (1, 1, 'F'),
         (1, 0, 'B'), (0, 0, 'B'), (1, 1, 'B'), (0, 1, 'B')]
    """
    sched = []
    for m in range(num_microbatches):
        for s in range(num_stages):
            sched.append((s, m, 'F'))
    for m in range(num_microbatches):
        for s in range(num_stages-1, -1, -1):
            sched.append((s,m,'B'))
    return sched
    



def peak_pipeline_activations(
    num_stages: int,
    num_microbatches: int,
    bytes_per_microbatch: int,
) -> int:
    """Compute peak activation memory (bytes) for a single pipeline stage.

    In the GPipe schedule, ALL M micro-batches complete their forward pass
    before ANY backward pass begins.  Therefore, a stage must store the
    activations for all M micro-batches simultaneously.

    Peak activation memory per stage = M * bytes_per_microbatch

    (This is one of GPipe's downsides; the 1F1B schedule reduces it to
    approximately num_stages * bytes_per_microbatch.)

    Args:
        num_stages: Number of pipeline stages (unused in GPipe but included
                    for the signature; used in 1F1B calculations).
        num_microbatches: Number of micro-batches M.
        bytes_per_microbatch: Memory (bytes) required to store one
                              micro-batch's activations in a single stage.

    Returns:
        Peak activation memory in bytes for a single pipeline stage.

    Example:
        >>> peak_pipeline_activations(4, 8, 1024 * 1024)
        8388608
    """
    return num_microbatches * bytes_per_microbatch
