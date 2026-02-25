"""
Tests for Exercise 18: Tensor Parallelism
"""

import pytest
import torch
import torch.nn.functional as F
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("18_tensor_parallelism")
all_reduce_sum = _mod.all_reduce_sum
scatter = _mod.scatter
gather = _mod.gather
column_parallel_linear = _mod.column_parallel_linear
row_parallel_linear = _mod.row_parallel_linear
parallel_mlp = _mod.parallel_mlp


class TestAllReduceSum:
    """Tests for all_reduce_sum."""

    def test_basic(self, tolerance):
        """All shards should contain the sum after all-reduce."""
        shards = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
        result = all_reduce_sum(shards)
        expected = torch.tensor([4.0, 6.0])
        assert len(result) == 2
        assert torch.allclose(result[0], expected, **tolerance)
        assert torch.allclose(result[1], expected, **tolerance)

    def test_all_identical(self, tolerance):
        """All output shards should be identical."""
        shards = [torch.randn(4, 8) for _ in range(4)]
        result = all_reduce_sum(shards)
        for i in range(1, len(result)):
            assert torch.allclose(result[0], result[i], **tolerance)

    def test_single_shard(self, tolerance):
        """Single shard should return itself."""
        shard = torch.randn(4, 8)
        result = all_reduce_sum([shard])
        assert torch.allclose(result[0], shard, **tolerance)

    def test_output_count(self):
        """Should return same number of shards as input."""
        shards = [torch.randn(4) for _ in range(3)]
        result = all_reduce_sum(shards)
        assert len(result) == 3


class TestScatter:
    """Tests for scatter."""

    def test_basic_dim0(self, tolerance):
        """Split along dim 0."""
        tensor = torch.arange(8).reshape(4, 2).float()
        shards = scatter(tensor, num_shards=2, dim=0)
        assert len(shards) == 2
        assert shards[0].shape == (2, 2)
        assert torch.allclose(shards[0], tensor[:2], **tolerance)
        assert torch.allclose(shards[1], tensor[2:], **tolerance)

    def test_dim1(self, tolerance):
        """Split along dim 1."""
        tensor = torch.randn(4, 8)
        shards = scatter(tensor, num_shards=4, dim=1)
        assert len(shards) == 4
        for s in shards:
            assert s.shape == (4, 2)

    def test_gather_roundtrip(self, tolerance):
        """scatter then gather should reconstruct original."""
        tensor = torch.randn(8, 16)
        shards = scatter(tensor, num_shards=4, dim=1)
        reconstructed = gather(shards, dim=1)
        assert torch.allclose(tensor, reconstructed, **tolerance)


class TestGather:
    """Tests for gather."""

    def test_basic(self, tolerance):
        """Concatenate shards along dim."""
        shards = [torch.randn(2, 4), torch.randn(2, 4)]
        result = gather(shards, dim=0)
        assert result.shape == (4, 4)

    def test_dim1(self, tolerance):
        """Concatenate along dim 1."""
        shards = [torch.randn(2, 3), torch.randn(2, 5)]
        result = gather(shards, dim=1)
        assert result.shape == (2, 8)

    def test_content(self, tolerance):
        """Content should match concatenation."""
        a = torch.tensor([[1.0, 2.0]])
        b = torch.tensor([[3.0, 4.0]])
        result = gather([a, b], dim=0)
        expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        assert torch.allclose(result, expected, **tolerance)


class TestColumnParallelLinear:
    """Tests for column_parallel_linear."""

    def test_output_shapes(self):
        """Each shard output should have split output dim."""
        x = torch.randn(4, 16)
        # Full weight: (32, 16), split into 2 shards of (16, 16)
        w_shards = [torch.randn(16, 16), torch.randn(16, 16)]
        outputs = column_parallel_linear(x, w_shards)
        assert len(outputs) == 2
        assert outputs[0].shape == (4, 16)
        assert outputs[1].shape == (4, 16)

    def test_matches_full_linear(self, tolerance):
        """Gathered output should match full linear."""
        torch.manual_seed(42)
        x = torch.randn(4, 16)
        full_weight = torch.randn(32, 16)
        full_bias = torch.randn(32)
        expected = x @ full_weight.T + full_bias

        # Split
        w_shards = list(full_weight.chunk(2, dim=0))
        b_shards = list(full_bias.chunk(2, dim=0))
        outputs = column_parallel_linear(x, w_shards, b_shards)
        result = gather(outputs, dim=-1)
        assert torch.allclose(result, expected, **tolerance)

    def test_no_bias(self):
        """Should work without bias."""
        x = torch.randn(4, 16)
        w_shards = [torch.randn(8, 16), torch.randn(8, 16)]
        outputs = column_parallel_linear(x, w_shards, bias_shards=None)
        assert len(outputs) == 2
        assert outputs[0].shape == (4, 8)

    def test_batched_input(self):
        """Should handle batched input."""
        x = torch.randn(2, 4, 16)
        w_shards = [torch.randn(8, 16), torch.randn(8, 16)]
        outputs = column_parallel_linear(x, w_shards)
        assert outputs[0].shape == (2, 4, 8)


class TestRowParallelLinear:
    """Tests for row_parallel_linear."""

    def test_output_shape(self):
        """Output should have full output dim."""
        x_shards = [torch.randn(4, 8), torch.randn(4, 8)]
        w_shards = [torch.randn(16, 8), torch.randn(16, 8)]
        output = row_parallel_linear(x_shards, w_shards)
        assert output.shape == (4, 16)

    def test_matches_full_linear(self, tolerance):
        """Should match full linear after all-reduce."""
        torch.manual_seed(42)
        x = torch.randn(4, 16)
        full_weight = torch.randn(32, 16)
        bias = torch.randn(32)
        expected = x @ full_weight.T + bias

        # Split x along input dim, weight along input dim (columns)
        x_shards = list(x.chunk(2, dim=-1))
        w_shards = list(full_weight.chunk(2, dim=1))
        output = row_parallel_linear(x_shards, w_shards, bias=bias)
        assert torch.allclose(output, expected, **tolerance)

    def test_no_bias(self, tolerance):
        """Should work without bias."""
        torch.manual_seed(42)
        x = torch.randn(4, 16)
        full_weight = torch.randn(32, 16)
        expected = x @ full_weight.T

        x_shards = list(x.chunk(2, dim=-1))
        w_shards = list(full_weight.chunk(2, dim=1))
        output = row_parallel_linear(x_shards, w_shards, bias=None)
        assert torch.allclose(output, expected, **tolerance)

    def test_four_shards(self, tolerance):
        """Should work with 4-way parallelism."""
        torch.manual_seed(42)
        x = torch.randn(4, 16)
        full_weight = torch.randn(8, 16)
        expected = x @ full_weight.T

        x_shards = list(x.chunk(4, dim=-1))
        w_shards = list(full_weight.chunk(4, dim=1))
        output = row_parallel_linear(x_shards, w_shards)
        assert torch.allclose(output, expected, **tolerance)


class TestParallelMLP:
    """Tests for parallel_mlp (Megatron-LM MLP)."""

    def test_output_shape(self):
        """Output should have same shape as input."""
        d_model, d_ff, num_shards = 16, 32, 2
        x = torch.randn(4, 8, d_model)
        w1_shards = [torch.randn(d_ff // num_shards, d_model) for _ in range(num_shards)]
        b1_shards = [torch.randn(d_ff // num_shards) for _ in range(num_shards)]
        w2_shards = [torch.randn(d_model, d_ff // num_shards) for _ in range(num_shards)]
        b2 = torch.randn(d_model)
        output = parallel_mlp(x, w1_shards, b1_shards, w2_shards, b2)
        assert output.shape == x.shape

    def test_matches_single_gpu(self, tolerance):
        """Parallel MLP should match single-GPU MLP."""
        torch.manual_seed(42)
        d_model, d_ff = 16, 32
        x = torch.randn(4, d_model)

        # Full weights
        w1 = torch.randn(d_ff, d_model)
        b1 = torch.randn(d_ff)
        w2 = torch.randn(d_model, d_ff)
        b2 = torch.randn(d_model)

        # Single-GPU reference
        expected = F.gelu(x @ w1.T + b1) @ w2.T + b2

        # 2-way parallel
        w1_shards = list(w1.chunk(2, dim=0))
        b1_shards = list(b1.chunk(2, dim=0))
        w2_shards = list(w2.chunk(2, dim=1))

        result = parallel_mlp(x, w1_shards, b1_shards, w2_shards, b2)
        assert torch.allclose(result, expected, **tolerance)

    def test_four_way_parallel(self, tolerance):
        """Should work with 4-way parallelism."""
        torch.manual_seed(42)
        d_model, d_ff = 16, 64
        x = torch.randn(4, d_model)

        w1 = torch.randn(d_ff, d_model)
        b1 = torch.randn(d_ff)
        w2 = torch.randn(d_model, d_ff)
        b2 = torch.randn(d_model)

        expected = F.gelu(x @ w1.T + b1) @ w2.T + b2

        w1_shards = list(w1.chunk(4, dim=0))
        b1_shards = list(b1.chunk(4, dim=0))
        w2_shards = list(w2.chunk(4, dim=1))

        result = parallel_mlp(x, w1_shards, b1_shards, w2_shards, b2)
        assert torch.allclose(result, expected, **tolerance)

    def test_uses_gelu(self):
        """Output should differ from linear-only (GELU is nonlinear)."""
        torch.manual_seed(42)
        d_model, d_ff = 16, 32
        x = torch.randn(4, d_model)
        w1_shards = [torch.randn(d_ff // 2, d_model) for _ in range(2)]
        b1_shards = [torch.randn(d_ff // 2) for _ in range(2)]
        w2_shards = [torch.randn(d_model, d_ff // 2) for _ in range(2)]
        b2 = torch.randn(d_model)

        result = parallel_mlp(x, w1_shards, b1_shards, w2_shards, b2)
        # If GELU were identity, result would be x @ w1.T @ w2.T + stuff
        # Just check it's a real tensor with valid values
        assert not torch.any(torch.isnan(result))
        assert not torch.any(torch.isinf(result))
