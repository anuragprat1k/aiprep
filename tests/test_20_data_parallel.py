"""
Tests for Exercise 20: DDP (real torch.distributed).
"""

import os
import sys
import typing

import pytest
import torch
import torch.distributed as dist

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.dist_test_utils import run_workers, setup_dist, teardown_dist
from tests.conftest import _import_exercise


def _load_mod():
    return _import_exercise("20_data_parallel")


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

def _broadcast_worker(rank, world_size, port, results, src_params, zero_shapes, src):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        if rank == src:
            params = [p.clone() for p in src_params]
        else:
            params = [torch.zeros(s) for s in zero_shapes]
        mod.ddp_broadcast_params(params, src=src, group=group)
        results[rank] = [p.clone() for p in params]
    finally:
        teardown_dist()


def _sync_grads_worker(rank, world_size, port, results, per_rank_grads):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        grads = [g.clone() for g in per_rank_grads[rank]]
        mod.ddp_sync_gradients(grads, group)
        results[rank] = [g.clone() for g in grads]
    finally:
        teardown_dist()


def _step_worker(rank, world_size, port, results, init_params, per_rank_grads, lr):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        params = [p.clone() for p in init_params]
        grads = [g.clone() for g in per_rank_grads[rank]]
        mod.ddp_step(params, grads, lr, group)
        results[rank] = [p.clone() for p in params]
    finally:
        teardown_dist()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBroadcastParams:
    def test_all_ranks_match_src(self):
        torch.manual_seed(0)
        src_params = [torch.randn(4, 3), torch.randn(5)]
        shapes = [tuple(p.shape) for p in src_params]
        N = 3
        results = run_workers(
            _broadcast_worker, N,
            src_params=src_params, zero_shapes=shapes, src=0,
        )
        for rank in range(N):
            for got, want in zip(results[rank], src_params):
                assert torch.allclose(got, want, atol=1e-6)

    def test_broadcast_from_non_zero_src(self):
        torch.manual_seed(1)
        src_params = [torch.randn(3)]
        shapes = [(3,)]
        N = 2
        results = run_workers(
            _broadcast_worker, N,
            src_params=src_params, zero_shapes=shapes, src=1,
        )
        for rank in range(N):
            assert torch.allclose(results[rank][0], src_params[0], atol=1e-6)


class TestSyncGradients:
    def test_averaged_across_ranks(self):
        # Rank 0 grads all 1s, rank 1 grads all 3s → mean = 2s
        per_rank_grads = {
            0: [torch.ones(4), torch.ones(2, 3)],
            1: [torch.ones(4) * 3.0, torch.ones(2, 3) * 3.0],
        }
        results = run_workers(_sync_grads_worker, 2, per_rank_grads=per_rank_grads)
        for rank in range(2):
            assert torch.allclose(results[rank][0], torch.ones(4) * 2.0, atol=1e-6)
            assert torch.allclose(results[rank][1], torch.ones(2, 3) * 2.0, atol=1e-6)

    def test_all_ranks_identical_after_sync(self):
        torch.manual_seed(7)
        per_rank_grads = {r: [torch.randn(5), torch.randn(3, 2)] for r in range(4)}
        results = run_workers(_sync_grads_worker, 4, per_rank_grads=per_rank_grads)
        for rank in range(1, 4):
            for got, ref in zip(results[rank], results[0]):
                assert torch.allclose(got, ref, atol=1e-6)

    def test_mean_not_sum(self):
        per_rank_grads = {0: [torch.ones(3)], 1: [torch.ones(3) * 5.0]}
        results = run_workers(_sync_grads_worker, 2, per_rank_grads=per_rank_grads)
        # Mean of 1 and 5 is 3 (not 6)
        assert torch.allclose(results[0][0], torch.ones(3) * 3.0, atol=1e-6)


class TestDDPStep:
    def test_equivalent_to_single_process_full_batch(self):
        """Running ddp_step on per-rank grads gives the same params as
        running SGD once on the mean-of-grads on a single process."""
        torch.manual_seed(42)
        init_params = [torch.randn(4, 3), torch.randn(4)]
        per_rank_grads = {
            0: [torch.randn(4, 3), torch.randn(4)],
            1: [torch.randn(4, 3), torch.randn(4)],
        }
        lr = 0.1
        mean_grads = [
            (per_rank_grads[0][i] + per_rank_grads[1][i]) / 2.0
            for i in range(len(init_params))
        ]
        expected = [p - lr * g for p, g in zip(init_params, mean_grads)]

        results = run_workers(
            _step_worker, 2,
            init_params=init_params, per_rank_grads=per_rank_grads, lr=lr,
        )
        for rank in range(2):
            for got, want in zip(results[rank], expected):
                assert torch.allclose(got, want, atol=1e-6)
