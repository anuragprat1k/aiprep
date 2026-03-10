"""
Tests for Exercise 24: Distributed Primitives

Each test spawns real gloo processes to validate the candidate's
implementations against expected distributed behavior.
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

WORLD_SIZE = 2


def _load_mod():
    return _import_exercise("24_dist_primitives")


# ---------------------------------------------------------------------------
# Worker functions — import exercise inside each worker for spawn compat
# ---------------------------------------------------------------------------

def _all_reduce_worker(rank, world_size, port, results, op, tensors):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        tensor = tensors[rank].clone()
        out = mod.do_all_reduce(tensor, group, op)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _all_gather_worker(rank, world_size, port, results, tensors):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        tensor = tensors[rank].clone()
        out = mod.do_all_gather(tensor, group, world_size)
        results[rank] = [t.clone() for t in out]
    finally:
        teardown_dist()


def _reduce_scatter_worker(rank, world_size, port, results, all_input_lists):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        input_list = [t.clone() for t in all_input_lists[rank]]
        out = mod.do_reduce_scatter(input_list, group)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _broadcast_worker(rank, world_size, port, results, src_tensor, src):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        if rank == src:
            tensor = src_tensor.clone()
        else:
            tensor = torch.zeros_like(src_tensor)
        out = mod.do_broadcast(tensor, group, src=src)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _gather_scatter_worker(rank, world_size, port, results, tensors):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        tensor = tensors[rank].clone()
        out = mod.do_gather_and_scatter(tensor, group, world_size)
        results[rank] = out.clone()
    finally:
        teardown_dist()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAllReduce:
    """Tests for do_all_reduce."""

    def test_sum(self):
        tensors = {0: torch.tensor([1.0, 2.0]), 1: torch.tensor([3.0, 4.0])}
        results = run_workers(_all_reduce_worker, WORLD_SIZE, op=dist.ReduceOp.SUM, tensors=tensors)
        expected = torch.tensor([4.0, 6.0])
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected), f"Rank {rank}: {results[rank]} != {expected}"

    def test_max(self):
        tensors = {0: torch.tensor([1.0, 5.0]), 1: torch.tensor([3.0, 2.0])}
        results = run_workers(_all_reduce_worker, WORLD_SIZE, op=dist.ReduceOp.MAX, tensors=tensors)
        expected = torch.tensor([3.0, 5.0])
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected)

    def test_min(self):
        tensors = {0: torch.tensor([1.0, 5.0]), 1: torch.tensor([3.0, 2.0])}
        results = run_workers(_all_reduce_worker, WORLD_SIZE, op=dist.ReduceOp.MIN, tensors=tensors)
        expected = torch.tensor([1.0, 2.0])
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected)

    def test_product(self):
        tensors = {0: torch.tensor([2.0, 3.0]), 1: torch.tensor([4.0, 5.0])}
        results = run_workers(_all_reduce_worker, WORLD_SIZE, op=dist.ReduceOp.PRODUCT, tensors=tensors)
        expected = torch.tensor([8.0, 15.0])
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected)

    def test_inplace(self):
        """all_reduce should return the same tensor (in-place semantics)."""
        tensors = {0: torch.tensor([1.0]), 1: torch.tensor([2.0])}
        results = run_workers(_all_reduce_worker, WORLD_SIZE, op=dist.ReduceOp.SUM, tensors=tensors)
        expected = torch.tensor([3.0])
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected)


class TestAllGather:
    """Tests for do_all_gather."""

    def test_basic(self):
        tensors = {0: torch.tensor([1.0, 2.0]), 1: torch.tensor([3.0, 4.0])}
        results = run_workers(_all_gather_worker, WORLD_SIZE, tensors=tensors)
        for rank in range(WORLD_SIZE):
            gathered = results[rank]
            assert len(gathered) == WORLD_SIZE
            assert torch.allclose(gathered[0], torch.tensor([1.0, 2.0]))
            assert torch.allclose(gathered[1], torch.tensor([3.0, 4.0]))

    def test_2d_tensors(self):
        tensors = {0: torch.tensor([[1.0, 2.0]]), 1: torch.tensor([[3.0, 4.0]])}
        results = run_workers(_all_gather_worker, WORLD_SIZE, tensors=tensors)
        for rank in range(WORLD_SIZE):
            gathered = results[rank]
            assert len(gathered) == WORLD_SIZE
            assert gathered[0].shape == (1, 2)

    def test_preallocated_list(self):
        """Output list must be pre-allocated (not empty)."""
        tensors = {0: torch.tensor([10.0]), 1: torch.tensor([20.0])}
        results = run_workers(_all_gather_worker, WORLD_SIZE, tensors=tensors)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank][0], torch.tensor([10.0]))
            assert torch.allclose(results[rank][1], torch.tensor([20.0]))


class TestReduceScatter:
    """Tests for do_reduce_scatter."""

    def test_basic(self):
        all_input_lists = {
            0: [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])],
            1: [torch.tensor([5.0, 6.0]), torch.tensor([7.0, 8.0])],
        }
        results = run_workers(_reduce_scatter_worker, WORLD_SIZE, all_input_lists=all_input_lists)
        assert torch.allclose(results[0], torch.tensor([6.0, 8.0]))
        assert torch.allclose(results[1], torch.tensor([10.0, 12.0]))

    def test_preallocated_output(self):
        all_input_lists = {
            0: [torch.tensor([1.0]), torch.tensor([2.0])],
            1: [torch.tensor([3.0]), torch.tensor([4.0])],
        }
        results = run_workers(_reduce_scatter_worker, WORLD_SIZE, all_input_lists=all_input_lists)
        assert torch.allclose(results[0], torch.tensor([4.0]))
        assert torch.allclose(results[1], torch.tensor([6.0]))


class TestBroadcast:
    """Tests for do_broadcast."""

    def test_from_rank0(self):
        src_tensor = torch.tensor([42.0, 99.0])
        results = run_workers(_broadcast_worker, WORLD_SIZE, src_tensor=src_tensor, src=0)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], src_tensor)

    def test_from_rank1(self):
        src_tensor = torch.tensor([7.0, 8.0, 9.0])
        results = run_workers(_broadcast_worker, WORLD_SIZE, src_tensor=src_tensor, src=1)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], src_tensor)


class TestGatherAndScatter:
    """Tests for do_gather_and_scatter (manual all-reduce via gather+scatter)."""

    def test_equivalent_to_all_reduce_sum(self):
        tensors = {0: torch.tensor([1.0, 2.0, 3.0]), 1: torch.tensor([4.0, 5.0, 6.0])}
        results = run_workers(_gather_scatter_worker, WORLD_SIZE, tensors=tensors)
        expected = torch.tensor([5.0, 7.0, 9.0])
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected)

    def test_identical_on_all_ranks(self):
        tensors = {0: torch.tensor([10.0]), 1: torch.tensor([20.0])}
        results = run_workers(_gather_scatter_worker, WORLD_SIZE, tensors=tensors)
        assert torch.allclose(results[0], results[1])
