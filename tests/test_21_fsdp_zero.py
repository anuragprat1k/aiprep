"""
Tests for Exercise 21: FSDP / ZeRO-3 (real torch.distributed).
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
    return _import_exercise("21_fsdp_zero")


def _fwd_worker(rank, world_size, port, results, x, w_shards, bias):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        out, full_w = mod.fsdp_forward(x, w_shards[rank], bias, group)
        results[rank] = {"out": out.clone(), "full_w": full_w.clone()}
    finally:
        teardown_dist()


def _fwd_bwd_worker(rank, world_size, port, results, x_per_rank, w_shards, bias, grad_out_per_rank):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        x = x_per_rank[rank]
        out, full_w = mod.fsdp_forward(x, w_shards[rank], bias, group)
        grad_out = grad_out_per_rank[rank]
        grad_in, grad_w_shard = mod.fsdp_backward(grad_out, x, full_w, group)
        results[rank] = {
            "grad_in": grad_in.clone(),
            "grad_w_shard": grad_w_shard.clone(),
        }
    finally:
        teardown_dist()


class TestFSDPForward:
    def test_output_matches_full_linear(self):
        torch.manual_seed(0)
        x = torch.randn(4, 8)
        full_w = torch.randn(16, 8)
        bias = torch.randn(16)
        expected = F.linear(x, full_w, bias)

        N = 2
        w_shards = list(full_w.chunk(N, dim=0))
        results = run_workers(_fwd_worker, N, x=x, w_shards=w_shards, bias=bias)
        for r in range(N):
            assert torch.allclose(results[r]["out"], expected, atol=1e-5)
            assert torch.allclose(results[r]["full_w"], full_w, atol=1e-6)

    def test_four_way_no_bias(self):
        torch.manual_seed(1)
        x = torch.randn(3, 8)
        full_w = torch.randn(16, 8)
        expected = F.linear(x, full_w, None)

        N = 4
        w_shards = list(full_w.chunk(N, dim=0))
        results = run_workers(_fwd_worker, N, x=x, w_shards=w_shards, bias=None)
        for r in range(N):
            assert torch.allclose(results[r]["out"], expected, atol=1e-5)


class TestFSDPBackward:
    def test_matches_reference_grads(self):
        torch.manual_seed(42)
        N = 2
        full_w = torch.randn(16, 8)
        bias = torch.randn(16)
        w_shards = list(full_w.chunk(N, dim=0))

        x_per_rank = {r: torch.randn(4, 8) for r in range(N)}
        grad_out_per_rank = {r: torch.randn(4, 16) for r in range(N)}

        results = run_workers(
            _fwd_bwd_worker, N,
            x_per_rank=x_per_rank, w_shards=w_shards, bias=bias,
            grad_out_per_rank=grad_out_per_rank,
        )

        for r in range(N):
            expected_grad_in = grad_out_per_rank[r] @ full_w
            assert torch.allclose(results[r]["grad_in"], expected_grad_in, atol=1e-5)

        summed_gw = sum(
            grad_out_per_rank[r].T @ x_per_rank[r] for r in range(N)
        )
        concat = torch.cat([results[r]["grad_w_shard"] for r in range(N)], dim=0)
        assert torch.allclose(concat, summed_gw, atol=1e-4)

    def test_shard_shape(self):
        torch.manual_seed(3)
        N = 4
        full_w = torch.randn(16, 8)
        w_shards = list(full_w.chunk(N, dim=0))
        x_per_rank = {r: torch.randn(2, 8) for r in range(N)}
        grad_out_per_rank = {r: torch.randn(2, 16) for r in range(N)}

        results = run_workers(
            _fwd_bwd_worker, N,
            x_per_rank=x_per_rank, w_shards=w_shards, bias=None,
            grad_out_per_rank=grad_out_per_rank,
        )
        for r in range(N):
            assert results[r]["grad_w_shard"].shape == (16 // N, 8)
