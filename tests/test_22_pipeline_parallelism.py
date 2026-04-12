"""
Tests for Exercise 22: Pipeline Parallelism (real torch.distributed send/recv).
"""

import os
import sys
import typing

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.dist_test_utils import run_workers, setup_dist, teardown_dist
from tests.conftest import _import_exercise


def _load_mod():
    return _import_exercise("22_pipeline_parallelism")


def _single_mb_worker(rank, world_size, port, results, microbatch, microbatch_shape,
                      weights, biases):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        mb = microbatch if rank == 0 else None
        out = mod.pipeline_forward(
            mb, microbatch_shape, weights[rank], biases[rank],
            rank, world_size, group,
        )
        results[rank] = out.clone() if out is not None else None
    finally:
        teardown_dist()


def _gpipe_worker(rank, world_size, port, results, microbatches, microbatch_shape,
                  num_microbatches, weights, biases):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        mbs = microbatches if rank == 0 else None
        out = mod.gpipe_run(
            mbs, microbatch_shape, num_microbatches,
            weights[rank], biases[rank], rank, world_size, group,
        )
        results[rank] = out.clone() if out is not None else None
    finally:
        teardown_dist()


def _reference_forward(x, weights, biases):
    h = x
    for w, b in zip(weights, biases):
        h = F.linear(h, w, b)
    return h


class TestPipelineForward:
    def test_two_stage_single_microbatch(self):
        torch.manual_seed(0)
        d = 8
        mb = torch.randn(3, d)
        N = 2
        weights = [torch.randn(d, d) for _ in range(N)]
        biases = [torch.randn(d) for _ in range(N)]
        expected = _reference_forward(mb, weights, biases)

        results = run_workers(
            _single_mb_worker, N,
            microbatch=mb, microbatch_shape=tuple(mb.shape),
            weights=weights, biases=biases,
        )
        assert results[0] is None
        assert torch.allclose(results[N - 1], expected, atol=1e-5)

    def test_four_stage_single_microbatch(self):
        torch.manual_seed(1)
        d = 6
        mb = torch.randn(2, d)
        N = 4
        weights = [torch.randn(d, d) for _ in range(N)]
        biases = [torch.randn(d) for _ in range(N)]
        expected = _reference_forward(mb, weights, biases)

        results = run_workers(
            _single_mb_worker, N,
            microbatch=mb, microbatch_shape=tuple(mb.shape),
            weights=weights, biases=biases,
        )
        for r in range(N - 1):
            assert results[r] is None
        assert torch.allclose(results[N - 1], expected, atol=1e-5)


class TestGPipeRun:
    def test_matches_reference(self):
        torch.manual_seed(42)
        d = 8
        M = 4
        N = 3
        mb_size = 2

        weights = [torch.randn(d, d) for _ in range(N)]
        biases = [torch.randn(d) for _ in range(N)]

        x_full = torch.randn(M * mb_size, d)
        microbatches = list(x_full.chunk(M, dim=0))
        expected = _reference_forward(x_full, weights, biases)

        results = run_workers(
            _gpipe_worker, N,
            microbatches=microbatches, microbatch_shape=tuple(microbatches[0].shape),
            num_microbatches=M, weights=weights, biases=biases,
        )
        for r in range(N - 1):
            assert results[r] is None
        assert torch.allclose(results[N - 1], expected, atol=1e-5)

    def test_two_stages_many_microbatches(self):
        torch.manual_seed(7)
        d = 4
        M = 8
        N = 2
        mb_size = 1

        weights = [torch.randn(d, d) for _ in range(N)]
        biases = [torch.randn(d) for _ in range(N)]
        x_full = torch.randn(M * mb_size, d)
        microbatches = list(x_full.chunk(M, dim=0))
        expected = _reference_forward(x_full, weights, biases)

        results = run_workers(
            _gpipe_worker, N,
            microbatches=microbatches, microbatch_shape=tuple(microbatches[0].shape),
            num_microbatches=M, weights=weights, biases=biases,
        )
        assert torch.allclose(results[N - 1], expected, atol=1e-5)
