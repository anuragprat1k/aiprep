"""
Tests for Exercise 21: Fully Sharded Data Parallel (FSDP) and ZeRO Optimizer
"""

import os
import sys

import pytest
import torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("21_fsdp_zero")
reduce_scatter = _mod.reduce_scatter
all_gather = _mod.all_gather
zero_memory_per_gpu = _mod.zero_memory_per_gpu
fsdp_forward = _mod.fsdp_forward
fsdp_backward = _mod.fsdp_backward


# ============================================================================
# reduce_scatter
# ============================================================================


class TestReduceScatter:
    def test_output_length(self):
        """Returns one shard per input worker."""
        shards = [torch.ones(4) for _ in range(4)]
        result = reduce_scatter(shards)
        assert len(result) == 4

    def test_shard_shape(self):
        """Each output shard has size dim0 // world_size."""
        shards = [torch.ones(8, 3) for _ in range(4)]
        result = reduce_scatter(shards)
        for shard in result:
            assert shard.shape == (2, 3)

    def test_two_workers_values(self, tolerance):
        """Verify reduce-scatter correctness for 2 workers."""
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        result = reduce_scatter([a, b])
        # sum = [[6, 8], [10, 12]]; worker 0 → [[6, 8]], worker 1 → [[10, 12]]
        assert torch.allclose(result[0], torch.tensor([[6.0, 8.0]]), **tolerance)
        assert torch.allclose(result[1], torch.tensor([[10.0, 12.0]]), **tolerance)

    def test_four_workers_sum_and_shard(self, tolerance):
        """Four workers, 1-D tensor: each gets a different quarter of the sum."""
        world_size = 4
        shards = [torch.ones(8) * (i + 1) for i in range(world_size)]
        # sum at each position = 1+2+3+4 = 10
        result = reduce_scatter(shards)
        for r in result:
            assert torch.allclose(r, torch.ones(2) * 10.0, **tolerance)

    def test_workers_receive_different_chunks(self, tolerance):
        """Different workers receive different parts of the reduced result."""
        a = torch.arange(8.0)
        b = torch.zeros(8)
        result = reduce_scatter([a, b])
        # sum = a; worker 0 gets first half, worker 1 gets second half
        assert torch.allclose(result[0], torch.arange(4.0), **tolerance)
        assert torch.allclose(result[1], torch.arange(4.0, 8.0), **tolerance)

    def test_independent_copies(self):
        """Mutating one output shard should not affect another."""
        shards = [torch.ones(4) for _ in range(2)]
        result = reduce_scatter(shards)
        result[0].fill_(0.0)
        assert not torch.all(result[1] == 0)


# ============================================================================
# all_gather
# ============================================================================


class TestAllGather:
    def test_output_length(self):
        """Returns one tensor per input worker."""
        shards = [torch.ones(3) for _ in range(4)]
        result = all_gather(shards)
        assert len(result) == 4

    def test_output_shape(self):
        """Each output tensor has shape (N * shard_size, ...)."""
        shards = [torch.ones(2, 3) for _ in range(4)]
        result = all_gather(shards)
        for r in result:
            assert r.shape == (8, 3)

    def test_all_workers_receive_same_value(self, tolerance):
        """All output tensors are identical."""
        shards = [torch.tensor([float(i)]) for i in range(4)]
        result = all_gather(shards)
        for r in result:
            assert torch.allclose(result[0], r, **tolerance)

    def test_concatenation_order(self, tolerance):
        """Output is concatenation of shards in original order."""
        s0 = torch.tensor([[1.0, 2.0]])
        s1 = torch.tensor([[3.0, 4.0]])
        result = all_gather([s0, s1])
        expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        assert torch.allclose(result[0], expected, **tolerance)

    def test_inverse_of_reduce_scatter(self, tolerance):
        """AllGather undoes a split (not reduce-scatter, but a plain scatter)."""
        # If we manually split a tensor, all_gather should reconstruct it.
        original = torch.arange(8.0)
        shards = [original[:4], original[4:]]
        result = all_gather(shards)
        assert torch.allclose(result[0], original, **tolerance)

    def test_independent_copies(self):
        """Mutating one result should not affect another."""
        shards = [torch.ones(2) for _ in range(3)]
        result = all_gather(shards)
        result[0].fill_(99.0)
        assert not torch.allclose(result[0], result[1])


# ============================================================================
# zero_memory_per_gpu
# ============================================================================


class TestZeroMemoryPerGPU:
    def test_ordering_mixed_precision(self):
        """ZeRO-3 < ZeRO-2 < ZeRO-1 < baseline."""
        mem = zero_memory_per_gpu(1_000_000, world_size=8)
        assert mem["zero3"] < mem["zero2"] < mem["zero1"] < mem["baseline"]

    def test_baseline_equals_ddp(self):
        """Baseline (ZeRO-0) matches DDP: 16 bytes/param for mixed precision."""
        mem = zero_memory_per_gpu(1_000_000, world_size=8, mixed_precision=True)
        assert mem["baseline"] == 16_000_000

    def test_zero3_scales_with_world_size(self):
        """ZeRO-3 memory scales as 1/world_size."""
        mem8 = zero_memory_per_gpu(1_000_000, world_size=8)
        mem16 = zero_memory_per_gpu(1_000_000, world_size=16)
        assert abs(mem8["zero3"] / mem16["zero3"] - 2.0) < 1e-6

    def test_zero1_only_shards_optimizer(self):
        """ZeRO-1 shards optimizer states only; params and grads are full."""
        p = 1_000_000
        N = 4
        mem = zero_memory_per_gpu(p, world_size=N, mixed_precision=True)
        expected = (2 + 2) * p + 12 * p / N   # params + grads full, opt sharded
        assert abs(mem["zero1"] - expected) < 1.0

    def test_zero2_shards_opt_and_grads(self):
        """ZeRO-2 shards gradients + optimizer; params are full."""
        p = 1_000_000
        N = 4
        mem = zero_memory_per_gpu(p, world_size=N, mixed_precision=True)
        expected = 2 * p + (2 + 12) * p / N   # params full, grads+opt sharded
        assert abs(mem["zero2"] - expected) < 1.0

    def test_zero3_all_sharded(self):
        """ZeRO-3 shards everything: 16/N bytes per param."""
        p = 1_000_000
        N = 8
        mem = zero_memory_per_gpu(p, world_size=N, mixed_precision=True)
        expected = 16 * p / N
        assert abs(mem["zero3"] - expected) < 1.0

    def test_required_keys(self):
        """Dict must contain baseline, zero1, zero2, zero3."""
        mem = zero_memory_per_gpu(100, world_size=4)
        for key in ("baseline", "zero1", "zero2", "zero3"):
            assert key in mem

    def test_full_precision_baseline(self):
        """Full precision baseline: 4+4+12 = 20 bytes/param."""
        mem = zero_memory_per_gpu(1_000_000, world_size=8, mixed_precision=False)
        assert mem["baseline"] == 20_000_000


# ============================================================================
# fsdp_forward
# ============================================================================


class TestFSDPForward:
    def test_output_shape(self):
        """Output shape is (..., out_features)."""
        x = torch.randn(3, 8)
        w0 = torch.randn(4, 8)
        w1 = torch.randn(4, 8)
        out, _ = fsdp_forward(x, [w0, w1])
        assert out.shape == (3, 16)

    def test_weight_shape(self):
        """Returned weight is the all-gathered full matrix."""
        x = torch.randn(2, 4)
        w0 = torch.randn(2, 4)
        w1 = torch.randn(2, 4)
        _, weight = fsdp_forward(x, [w0, w1])
        assert weight.shape == (4, 4)

    def test_matches_standard_linear(self, tolerance):
        """Output matches torch.nn.functional.linear with gathered weight."""
        import torch.nn.functional as F
        x = torch.randn(5, 8)
        w0 = torch.randn(4, 8)
        w1 = torch.randn(4, 8)
        out, weight = fsdp_forward(x, [w0, w1])
        expected = F.linear(x, weight)
        assert torch.allclose(out, expected, **tolerance)

    def test_with_bias(self, tolerance):
        """Bias is correctly added to the output."""
        import torch.nn.functional as F
        x = torch.randn(3, 4)
        w0 = torch.randn(2, 4)
        w1 = torch.randn(2, 4)
        bias = torch.randn(4)
        out, weight = fsdp_forward(x, [w0, w1], bias=bias)
        expected = F.linear(x, weight, bias)
        assert torch.allclose(out, expected, **tolerance)

    def test_four_shards(self):
        """Works with four weight shards."""
        x = torch.randn(2, 8)
        shards = [torch.randn(2, 8) for _ in range(4)]
        out, w = fsdp_forward(x, shards)
        assert out.shape == (2, 8)
        assert w.shape == (8, 8)


# ============================================================================
# fsdp_backward
# ============================================================================


class TestFSDPBackward:
    def test_grad_input_shape(self):
        """grad_input has the same shape as x."""
        grad_out = torch.randn(3, 8)
        x = torch.randn(3, 4)
        weight = torch.randn(8, 4)
        grad_in, _ = fsdp_backward(grad_out, x, weight, world_size=2)
        assert grad_in.shape == x.shape

    def test_grad_weight_shard_count(self):
        """Number of gradient shards equals world_size."""
        grad_out = torch.randn(3, 8)
        x = torch.randn(3, 4)
        weight = torch.randn(8, 4)
        _, shards = fsdp_backward(grad_out, x, weight, world_size=4)
        assert len(shards) == 4

    def test_grad_weight_shard_shape(self):
        """Each shard has shape (out_features // world_size, in_features)."""
        grad_out = torch.randn(3, 8)
        x = torch.randn(3, 4)
        weight = torch.randn(8, 4)
        _, shards = fsdp_backward(grad_out, x, weight, world_size=4)
        for s in shards:
            assert s.shape == (2, 4)

    def test_grad_input_correct(self, tolerance):
        """grad_input = grad_output @ weight."""
        grad_out = torch.randn(5, 6)
        x = torch.randn(5, 3)
        weight = torch.randn(6, 3)
        grad_in, _ = fsdp_backward(grad_out, x, weight, world_size=2)
        expected = grad_out @ weight
        assert torch.allclose(grad_in, expected, **tolerance)

    def test_grad_weight_shards_partition_full_gradient(self, tolerance):
        """Concatenated shards reconstruct the full grad_weight."""
        grad_out = torch.randn(4, 8)
        x = torch.randn(4, 6)
        weight = torch.randn(8, 6)
        _, shards = fsdp_backward(grad_out, x, weight, world_size=4)
        reconstructed = torch.cat(shards, dim=0)
        # Full grad_weight = grad_out^T @ x
        expected = grad_out.t() @ x
        assert torch.allclose(reconstructed, expected, **tolerance)

    def test_two_workers(self):
        """Smoke test with world_size=2."""
        grad_out = torch.randn(3, 4)
        x = torch.randn(3, 5)
        weight = torch.randn(4, 5)
        grad_in, shards = fsdp_backward(grad_out, x, weight, world_size=2)
        assert grad_in.shape == (3, 5)
        assert len(shards) == 2
        assert shards[0].shape == (2, 5)
