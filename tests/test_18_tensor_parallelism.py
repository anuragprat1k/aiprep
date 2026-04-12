"""
Tests for Exercise 18: Tensor Parallelism (real torch.distributed).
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
    return _import_exercise("18_tensor_parallelism")


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

def _col_worker(rank, world_size, port, results, x, w_shards, b_shards):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        out = mod.column_parallel_linear(x, w_shards[rank], b_shards[rank] if b_shards else None, group)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _row_worker(rank, world_size, port, results, x_shards, w_shards, bias):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        out = mod.row_parallel_linear(x_shards[rank], w_shards[rank], bias, group)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _mlp_worker(rank, world_size, port, results, x, w1_shards, b1_shards, w2_shards, b2):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        out = mod.parallel_mlp(
            x, w1_shards[rank], b1_shards[rank] if b1_shards else None,
            w2_shards[rank], b2, group,
        )
        results[rank] = out.clone()
    finally:
        teardown_dist()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestColumnParallelLinear:
    def test_matches_full_linear_concat(self):
        torch.manual_seed(0)
        x = torch.randn(4, 16)
        full_w = torch.randn(32, 16)
        full_b = torch.randn(32)
        expected = x @ full_w.T + full_b

        N = 2
        w_shards = list(full_w.chunk(N, dim=0))
        b_shards = list(full_b.chunk(N, dim=0))
        results = run_workers(_col_worker, N, x=x, w_shards=w_shards, b_shards=b_shards)
        concatenated = torch.cat([results[r] for r in range(N)], dim=-1)
        assert torch.allclose(concatenated, expected, atol=1e-5)

    def test_no_bias(self):
        torch.manual_seed(1)
        x = torch.randn(4, 16)
        full_w = torch.randn(16, 16)
        expected = x @ full_w.T

        N = 2
        w_shards = list(full_w.chunk(N, dim=0))
        results = run_workers(_col_worker, N, x=x, w_shards=w_shards, b_shards=None)
        concatenated = torch.cat([results[r] for r in range(N)], dim=-1)
        assert torch.allclose(concatenated, expected, atol=1e-5)


class TestRowParallelLinear:
    def test_matches_full_linear(self):
        torch.manual_seed(2)
        x = torch.randn(4, 16)
        full_w = torch.randn(32, 16)
        bias = torch.randn(32)
        expected = x @ full_w.T + bias

        N = 2
        x_shards = list(x.chunk(N, dim=-1))
        w_shards = list(full_w.chunk(N, dim=1))
        results = run_workers(_row_worker, N, x_shards=x_shards, w_shards=w_shards, bias=bias)
        for r in range(N):
            assert torch.allclose(results[r], expected, atol=1e-5)

    def test_no_bias(self):
        torch.manual_seed(3)
        x = torch.randn(4, 16)
        full_w = torch.randn(32, 16)
        expected = x @ full_w.T

        N = 2
        x_shards = list(x.chunk(N, dim=-1))
        w_shards = list(full_w.chunk(N, dim=1))
        results = run_workers(_row_worker, N, x_shards=x_shards, w_shards=w_shards, bias=None)
        for r in range(N):
            assert torch.allclose(results[r], expected, atol=1e-5)


class TestParallelMLP:
    def test_matches_single_gpu_2way(self):
        torch.manual_seed(42)
        d_model, d_ff = 16, 32
        x = torch.randn(4, d_model)
        w1 = torch.randn(d_ff, d_model)
        b1 = torch.randn(d_ff)
        w2 = torch.randn(d_model, d_ff)
        b2 = torch.randn(d_model)
        expected = F.gelu(x @ w1.T + b1) @ w2.T + b2

        N = 2
        w1_shards = list(w1.chunk(N, dim=0))
        b1_shards = list(b1.chunk(N, dim=0))
        w2_shards = list(w2.chunk(N, dim=1))
        results = run_workers(
            _mlp_worker, N,
            x=x, w1_shards=w1_shards, b1_shards=b1_shards,
            w2_shards=w2_shards, b2=b2,
        )
        for r in range(N):
            assert torch.allclose(results[r], expected, atol=1e-5)

    def test_matches_single_gpu_4way(self):
        torch.manual_seed(7)
        d_model, d_ff = 16, 64
        x = torch.randn(4, d_model)
        w1 = torch.randn(d_ff, d_model)
        b1 = torch.randn(d_ff)
        w2 = torch.randn(d_model, d_ff)
        b2 = torch.randn(d_model)
        expected = F.gelu(x @ w1.T + b1) @ w2.T + b2

        N = 4
        w1_shards = list(w1.chunk(N, dim=0))
        b1_shards = list(b1.chunk(N, dim=0))
        w2_shards = list(w2.chunk(N, dim=1))
        results = run_workers(
            _mlp_worker, N,
            x=x, w1_shards=w1_shards, b1_shards=b1_shards,
            w2_shards=w2_shards, b2=b2,
        )
        for r in range(N):
            assert torch.allclose(results[r], expected, atol=1e-5)
