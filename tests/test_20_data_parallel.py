"""
Tests for Exercise 20: Data Parallel Training (DDP)
"""

import os
import sys

import pytest
import torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("20_data_parallel")
all_reduce = _mod.all_reduce
broadcast = _mod.broadcast
ddp_sync_gradients = _mod.ddp_sync_gradients
ddp_memory_per_gpu = _mod.ddp_memory_per_gpu


# ============================================================================
# all_reduce
# ============================================================================


class TestAllReduce:
    def test_two_workers_sum(self, tolerance):
        """Sum of two shards is returned to both workers."""
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([4.0, 5.0, 6.0])
        result = all_reduce([a, b])
        expected = torch.tensor([5.0, 7.0, 9.0])
        assert torch.allclose(result[0], expected, **tolerance)
        assert torch.allclose(result[1], expected, **tolerance)

    def test_all_workers_receive_same_value(self, tolerance):
        """Every worker's output tensor is identical."""
        shards = [torch.randn(8) for _ in range(4)]
        result = all_reduce(shards)
        for i in range(1, 4):
            assert torch.allclose(result[0], result[i], **tolerance)

    def test_output_length_matches_input(self):
        """Number of output tensors equals number of input shards."""
        shards = [torch.randn(5) for _ in range(6)]
        result = all_reduce(shards)
        assert len(result) == 6

    def test_sum_is_correct_for_four_workers(self, tolerance):
        """Verify element-wise sum for four workers."""
        shards = [torch.ones(4) * (i + 1) for i in range(4)]  # 1, 2, 3, 4
        result = all_reduce(shards)
        expected = torch.ones(4) * 10.0
        assert torch.allclose(result[0], expected, **tolerance)

    def test_output_is_independent_copy(self):
        """Mutating one output should not affect another."""
        shards = [torch.ones(3), torch.ones(3)]
        result = all_reduce(shards)
        result[0].fill_(99.0)
        assert not torch.allclose(result[0], result[1])

    def test_2d_tensors(self, tolerance):
        """Works on 2-D tensors."""
        a = torch.ones(2, 3)
        b = torch.ones(2, 3) * 2
        result = all_reduce([a, b])
        assert result[0].shape == (2, 3)
        assert torch.allclose(result[0], torch.ones(2, 3) * 3, **tolerance)

    def test_single_worker(self, tolerance):
        """With one worker, output equals input."""
        t = torch.tensor([1.0, 2.0, 3.0])
        result = all_reduce([t])
        assert torch.allclose(result[0], t, **tolerance)


# ============================================================================
# broadcast
# ============================================================================


class TestBroadcast:
    def test_returns_correct_number_of_copies(self):
        """Returns exactly num_workers copies."""
        t = torch.randn(4)
        result = broadcast(t, 5)
        assert len(result) == 5

    def test_all_copies_equal_source(self, tolerance):
        """Every copy equals the source tensor."""
        t = torch.tensor([1.0, 2.0, 3.0])
        result = broadcast(t, 4)
        for copy in result:
            assert torch.allclose(copy, t, **tolerance)

    def test_copies_are_independent(self):
        """Mutating one copy does not affect others."""
        t = torch.tensor([1.0, 2.0])
        result = broadcast(t, 3)
        result[0].fill_(0.0)
        assert torch.allclose(result[1], t)
        assert torch.allclose(result[2], t)

    def test_2d_tensor(self, tolerance):
        """Handles multi-dimensional tensors."""
        t = torch.randn(3, 4)
        result = broadcast(t, 2)
        assert result[0].shape == (3, 4)
        assert torch.allclose(result[0], t, **tolerance)

    def test_single_worker(self, tolerance):
        """Works with num_workers=1."""
        t = torch.tensor([7.0])
        result = broadcast(t, 1)
        assert len(result) == 1
        assert torch.allclose(result[0], t, **tolerance)


# ============================================================================
# ddp_sync_gradients
# ============================================================================


class TestDDPSyncGradients:
    def test_average_two_workers(self, tolerance):
        """Gradients from two workers are averaged correctly."""
        g0 = [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]
        g1 = [torch.tensor([3.0, 4.0]), torch.tensor([5.0])]
        avg = ddp_sync_gradients([g0, g1])
        assert torch.allclose(avg[0], torch.tensor([2.0, 3.0]), **tolerance)
        assert torch.allclose(avg[1], torch.tensor([4.0]), **tolerance)

    def test_average_four_workers(self, tolerance):
        """Average of four identical gradient sets equals the shared value."""
        shared = [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0])]
        grads = [shared for _ in range(4)]
        avg = ddp_sync_gradients(grads)
        assert torch.allclose(avg[0], shared[0], **tolerance)
        assert torch.allclose(avg[1], shared[1], **tolerance)

    def test_output_num_params(self):
        """Output has the same number of tensors as there are parameters."""
        grads = [[torch.randn(3), torch.randn(2), torch.randn(5)] for _ in range(3)]
        avg = ddp_sync_gradients(grads)
        assert len(avg) == 3

    def test_output_shapes_match_input(self):
        """Each averaged gradient has the same shape as the input gradients."""
        grads = [[torch.randn(2, 3), torch.randn(4)] for _ in range(2)]
        avg = ddp_sync_gradients(grads)
        assert avg[0].shape == (2, 3)
        assert avg[1].shape == (4,)

    def test_single_worker(self, tolerance):
        """With one worker, output equals its gradients unchanged."""
        grads = [[torch.tensor([1.0, 2.0]), torch.tensor([3.0])]]
        avg = ddp_sync_gradients(grads)
        assert torch.allclose(avg[0], torch.tensor([1.0, 2.0]), **tolerance)

    def test_averaged_not_summed(self, tolerance):
        """Ensure result is mean, not sum (divide by world_size)."""
        g0 = [torch.ones(4)]
        g1 = [torch.ones(4) * 3.0]
        avg = ddp_sync_gradients([g0, g1])
        # Mean of 1 and 3 is 2, not 4 (which would be the sum)
        assert torch.allclose(avg[0], torch.ones(4) * 2.0, **tolerance)


# ============================================================================
# ddp_memory_per_gpu
# ============================================================================


class TestDDPMemoryPerGPU:
    def test_mixed_precision_total(self):
        """fp16 params/grads + fp32 optimizer = 16 bytes/param."""
        mem = ddp_memory_per_gpu(1_000_000, mixed_precision=True)
        assert mem["total"] == 16_000_000

    def test_full_precision_total(self):
        """fp32 params/grads + fp32 optimizer = 20 bytes/param."""
        mem = ddp_memory_per_gpu(1_000_000, mixed_precision=False)
        assert mem["total"] == 20_000_000

    def test_mixed_precision_breakdown(self):
        """Individual components are correct for mixed precision."""
        mem = ddp_memory_per_gpu(1_000_000, mixed_precision=True)
        assert mem["parameters"] == 2_000_000   # 2 bytes fp16
        assert mem["gradients"] == 2_000_000    # 2 bytes fp16
        assert mem["optimizer"] == 12_000_000   # 12 bytes fp32

    def test_full_precision_breakdown(self):
        """Individual components are correct for full precision."""
        mem = ddp_memory_per_gpu(1_000_000, mixed_precision=False)
        assert mem["parameters"] == 4_000_000
        assert mem["gradients"] == 4_000_000
        assert mem["optimizer"] == 12_000_000

    def test_total_equals_sum_of_components(self):
        """Total must equal sum of parameters + gradients + optimizer."""
        mem = ddp_memory_per_gpu(500_000, mixed_precision=True)
        assert mem["total"] == mem["parameters"] + mem["gradients"] + mem["optimizer"]

    def test_scales_linearly_with_num_params(self):
        """Doubling num_params doubles all memory values."""
        mem1 = ddp_memory_per_gpu(1_000_000)
        mem2 = ddp_memory_per_gpu(2_000_000)
        assert mem2["total"] == 2 * mem1["total"]

    def test_returns_required_keys(self):
        """Dict must contain all four required keys."""
        mem = ddp_memory_per_gpu(100)
        for key in ("parameters", "gradients", "optimizer", "total"):
            assert key in mem
