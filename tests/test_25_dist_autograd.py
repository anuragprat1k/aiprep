"""
Tests for Exercise 25: Distributed Autograd

Tests forward and backward correctness of autograd-wrapped distributed ops.
"""

import os
import sys
import typing

import pytest
import torch
import torch.distributed as dist
from torch.nn import functional as F

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.dist_test_utils import run_workers, setup_dist, teardown_dist
from tests.conftest import _import_exercise

WORLD_SIZE = 2


def _load_mod():
    return _import_exercise("25_dist_autograd")


# ---------------------------------------------------------------------------
# Worker functions — import exercise inside each for spawn compatibility
# ---------------------------------------------------------------------------

def _all_gather_forward_worker(rank, world_size, port, results, full_tensor, dim):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        chunks = full_tensor.chunk(world_size, dim=dim)
        local = chunks[rank].contiguous()
        out = mod.AllGatherAutograd.apply(local, group, world_size, dim)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _all_gather_backward_worker(rank, world_size, port, results, full_tensor, dim):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        chunks = full_tensor.chunk(world_size, dim=dim)
        local = chunks[rank].clone().requires_grad_(True)
        out = mod.AllGatherAutograd.apply(local, group, world_size, dim)
        out.sum().backward()
        results[rank] = local.grad.clone()
    finally:
        teardown_dist()


def _reduce_scatter_forward_worker(rank, world_size, port, results, full_tensor, dim):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        out = mod.ReduceScatterAutograd.apply(full_tensor.clone(), group, world_size, dim)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _reduce_scatter_backward_worker(rank, world_size, port, results, full_tensor, dim):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        local = full_tensor.clone().requires_grad_(True)
        out = mod.ReduceScatterAutograd.apply(local, group, world_size, dim)
        out.sum().backward()
        results[rank] = local.grad.clone()
    finally:
        teardown_dist()


def _log_softmax_forward_worker(rank, world_size, port, results, full_tensor, dim):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        chunks = full_tensor.chunk(world_size, dim=dim)
        local = chunks[rank].contiguous()
        out = mod.compute_log_softmax(local, group, dim=dim)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _log_softmax_backward_worker(rank, world_size, port, results, full_tensor, dim):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        chunks = full_tensor.chunk(world_size, dim=dim)
        local = chunks[rank].clone().requires_grad_(True)
        out = mod.compute_log_softmax(local, group, dim=dim)
        out.sum().backward()
        results[rank] = local.grad.clone()
    finally:
        teardown_dist()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAllGatherAutograd:
    """Tests for AllGatherAutograd."""

    def test_forward_dim0(self):
        full = torch.randn(4, 3)
        results = run_workers(_all_gather_forward_worker, WORLD_SIZE, full_tensor=full, dim=0)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], full, atol=1e-5)

    def test_forward_dim1(self):
        full = torch.randn(3, 4)
        results = run_workers(_all_gather_forward_worker, WORLD_SIZE, full_tensor=full, dim=1)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], full, atol=1e-5)

    def test_backward_slices_correctly(self):
        full = torch.randn(4, 3)
        results = run_workers(_all_gather_backward_worker, WORLD_SIZE, full_tensor=full, dim=0)
        for rank in range(WORLD_SIZE):
            expected = torch.ones(2, 3)
            assert torch.allclose(results[rank], expected, atol=1e-5)


class TestReduceScatterAutograd:
    """Tests for ReduceScatterAutograd."""

    def test_forward(self):
        full = torch.randn(4, 3)
        results = run_workers(_reduce_scatter_forward_worker, WORLD_SIZE, full_tensor=full, dim=0)
        chunks = full.chunk(WORLD_SIZE, dim=0)
        for rank in range(WORLD_SIZE):
            expected = chunks[rank] * WORLD_SIZE
            assert torch.allclose(results[rank], expected, atol=1e-5)

    def test_backward_all_gathers(self):
        full = torch.randn(4, 3)
        results = run_workers(_reduce_scatter_backward_worker, WORLD_SIZE, full_tensor=full, dim=0)
        for rank in range(WORLD_SIZE):
            expected = torch.ones(4, 3)
            assert torch.allclose(results[rank], expected, atol=1e-5)


class TestDistLogSoftmax:
    """Tests for DistLogSoftmax (context-parallel log-softmax)."""

    def test_forward_1d(self):
        full = torch.randn(8)
        expected = F.log_softmax(full, dim=0)
        results = run_workers(_log_softmax_forward_worker, WORLD_SIZE, full_tensor=full, dim=0)
        gathered = torch.cat([results[i] for i in range(WORLD_SIZE)], dim=0)
        assert torch.allclose(gathered, expected, atol=1e-5)

    def test_forward_2d(self):
        full = torch.randn(4, 8)
        expected = F.log_softmax(full, dim=1)
        results = run_workers(_log_softmax_forward_worker, WORLD_SIZE, full_tensor=full, dim=1)
        gathered = torch.cat([results[i] for i in range(WORLD_SIZE)], dim=1)
        assert torch.allclose(gathered, expected, atol=1e-5)

    def test_forward_large_values(self):
        full = torch.randn(4, 8) * 500 + 1000
        expected = F.log_softmax(full, dim=1)
        results = run_workers(_log_softmax_forward_worker, WORLD_SIZE, full_tensor=full, dim=1)
        gathered = torch.cat([results[i] for i in range(WORLD_SIZE)], dim=1)
        assert torch.allclose(gathered, expected, atol=1e-4)

    def test_backward_2d(self):
        full = torch.randn(4, 8)
        full_ref = full.clone().requires_grad_(True)
        ref_out = F.log_softmax(full_ref, dim=1)
        ref_out.sum().backward()
        expected_grad = full_ref.grad

        results = run_workers(_log_softmax_backward_worker, WORLD_SIZE, full_tensor=full, dim=1)
        gathered_grad = torch.cat([results[i] for i in range(WORLD_SIZE)], dim=1)
        assert torch.allclose(gathered_grad, expected_grad, atol=1e-5)

    def test_forward_3d(self):
        full = torch.randn(2, 8, 4)
        expected = F.log_softmax(full, dim=1)
        results = run_workers(_log_softmax_forward_worker, WORLD_SIZE, full_tensor=full, dim=1)
        gathered = torch.cat([results[i] for i in range(WORLD_SIZE)], dim=1)
        assert torch.allclose(gathered, expected, atol=1e-5)
