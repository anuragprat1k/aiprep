"""
Tests for Exercise 23: Vocab Parallel Cross Entropy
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

_mod = _import_exercise("23_vocab_parallel_cross_entropy")
naive_cross_entropy_parallel = _mod.naive_cross_entropy_parallel
vocab_parallel_log_sum_exp = _mod.vocab_parallel_log_sum_exp
vocab_parallel_target_logits = _mod.vocab_parallel_target_logits
vocab_parallel_cross_entropy = _mod.vocab_parallel_cross_entropy
estimate_memory_savings = _mod.estimate_memory_savings


class TestNaiveCrossEntropyParallel:
    """Tests for naive_cross_entropy_parallel."""

    def test_matches_pytorch_ce(self, tolerance):
        """Should match PyTorch's cross_entropy on gathered logits."""
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        expected = F.cross_entropy(logits, labels)

        shards = list(logits.chunk(2, dim=-1))
        result = naive_cross_entropy_parallel(shards, labels)
        assert torch.allclose(result, expected, **tolerance)

    def test_ignore_index(self, tolerance):
        """Should correctly handle ignore_index."""
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        labels[0] = -100
        labels[3] = -100
        expected = F.cross_entropy(logits, labels, ignore_index=-100)

        shards = list(logits.chunk(4, dim=-1))
        result = naive_cross_entropy_parallel(shards, labels, ignore_index=-100)
        assert torch.allclose(result, expected, **tolerance)

    def test_four_shards(self, tolerance):
        """Should work with 4-way sharding."""
        torch.manual_seed(42)
        logits = torch.randn(16, 200)
        labels = torch.randint(0, 200, (16,))
        expected = F.cross_entropy(logits, labels)

        shards = list(logits.chunk(4, dim=-1))
        result = naive_cross_entropy_parallel(shards, labels)
        assert torch.allclose(result, expected, **tolerance)

    def test_scalar_output(self):
        """Output should be a scalar."""
        logits = torch.randn(4, 20)
        labels = torch.randint(0, 20, (4,))
        shards = list(logits.chunk(2, dim=-1))
        result = naive_cross_entropy_parallel(shards, labels)
        assert result.dim() == 0


class TestVocabParallelLogSumExp:
    """Tests for vocab_parallel_log_sum_exp."""

    def test_matches_torch_logsumexp(self, tolerance):
        """Should match torch.logsumexp on the full logits."""
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        expected = torch.logsumexp(logits, dim=-1)

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_log_sum_exp(shards)
        assert torch.allclose(result, expected, **tolerance)

    def test_numerical_stability(self, tolerance):
        """Should be stable with large logit values."""
        torch.manual_seed(42)
        logits = torch.randn(8, 100) * 100 + 500
        expected = torch.logsumexp(logits, dim=-1)

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_log_sum_exp(shards)
        assert torch.allclose(result, expected, **tolerance)
        assert not torch.any(torch.isinf(result))

    def test_four_shards(self, tolerance):
        """Should work with 4-way sharding."""
        torch.manual_seed(42)
        logits = torch.randn(16, 200)
        expected = torch.logsumexp(logits, dim=-1)

        shards = list(logits.chunk(4, dim=-1))
        result = vocab_parallel_log_sum_exp(shards)
        assert torch.allclose(result, expected, **tolerance)

    def test_eight_shards(self, tolerance):
        """Should work with 8-way sharding."""
        torch.manual_seed(42)
        logits = torch.randn(4, 800)
        expected = torch.logsumexp(logits, dim=-1)

        shards = list(logits.chunk(8, dim=-1))
        result = vocab_parallel_log_sum_exp(shards)
        assert torch.allclose(result, expected, **tolerance)

    def test_output_shape(self):
        """Output shape should be (batch_seq,)."""
        logits = torch.randn(8, 100)
        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_log_sum_exp(shards)
        assert result.shape == (8,)


class TestVocabParallelTargetLogits:
    """Tests for vocab_parallel_target_logits."""

    def test_matches_direct_gather(self, tolerance):
        """Should match directly indexing the full logits."""
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        expected = logits[torch.arange(8), labels]

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_target_logits(shards, labels, [0, 50])
        assert torch.allclose(result, expected, **tolerance)

    def test_shard_boundary_targets(self, tolerance):
        """Targets at shard boundaries should work correctly."""
        torch.manual_seed(42)
        logits = torch.randn(4, 100)
        # Labels at boundaries: 0, 49 (end of shard 0), 50 (start of shard 1), 99
        labels = torch.tensor([0, 49, 50, 99])
        expected = logits[torch.arange(4), labels]

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_target_logits(shards, labels, [0, 50])
        assert torch.allclose(result, expected, **tolerance)

    def test_all_in_one_shard(self, tolerance):
        """All targets in the same shard should work."""
        torch.manual_seed(42)
        logits = torch.randn(4, 100)
        labels = torch.tensor([10, 20, 30, 40])  # All in shard 0
        expected = logits[torch.arange(4), labels]

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_target_logits(shards, labels, [0, 50])
        assert torch.allclose(result, expected, **tolerance)

    def test_four_shards(self, tolerance):
        """Should work with 4-way sharding."""
        torch.manual_seed(42)
        logits = torch.randn(8, 200)
        labels = torch.randint(0, 200, (8,))
        expected = logits[torch.arange(8), labels]

        shards = list(logits.chunk(4, dim=-1))
        result = vocab_parallel_target_logits(shards, labels, [0, 50, 100, 150])
        assert torch.allclose(result, expected, **tolerance)

    def test_output_shape(self):
        """Output shape should be (batch_seq,)."""
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_target_logits(shards, labels, [0, 50])
        assert result.shape == (8,)


class TestVocabParallelCrossEntropy:
    """Tests for vocab_parallel_cross_entropy."""

    def test_matches_pytorch_ce(self, tolerance):
        """Should match PyTorch's cross_entropy."""
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        expected = F.cross_entropy(logits, labels)

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_cross_entropy(shards, labels)
        assert torch.allclose(result, expected, **tolerance)

    def test_matches_naive(self, tolerance):
        """Should match the naive all-gather approach."""
        torch.manual_seed(42)
        logits = torch.randn(16, 200)
        labels = torch.randint(0, 200, (16,))

        shards = list(logits.chunk(4, dim=-1))
        naive_result = naive_cross_entropy_parallel(shards, labels)
        parallel_result = vocab_parallel_cross_entropy(shards, labels)
        assert torch.allclose(parallel_result, naive_result, **tolerance)

    def test_ignore_index(self, tolerance):
        """Should correctly handle ignore_index."""
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        labels[0] = -100
        labels[3] = -100
        expected = F.cross_entropy(logits, labels, ignore_index=-100)

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_cross_entropy(shards, labels, ignore_index=-100)
        assert torch.allclose(result, expected, **tolerance)

    def test_all_ignored(self):
        """When all tokens are ignored, loss should be 0."""
        logits = torch.randn(4, 100)
        labels = torch.full((4,), -100, dtype=torch.long)
        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_cross_entropy(shards, labels)
        assert result.item() == 0.0

    def test_numerical_stability(self, tolerance):
        """Should be stable with large logit values."""
        torch.manual_seed(42)
        logits = torch.randn(8, 100) * 100 + 500
        labels = torch.randint(0, 100, (8,))
        expected = F.cross_entropy(logits, labels)

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_cross_entropy(shards, labels)
        assert torch.allclose(result, expected, **tolerance)
        assert not torch.any(torch.isnan(result))

    def test_two_gpus(self, tolerance):
        """Should work with 2 GPUs."""
        torch.manual_seed(42)
        logits = torch.randn(8, 50)
        labels = torch.randint(0, 50, (8,))
        expected = F.cross_entropy(logits, labels)

        shards = list(logits.chunk(2, dim=-1))
        result = vocab_parallel_cross_entropy(shards, labels)
        assert torch.allclose(result, expected, **tolerance)

    def test_four_gpus(self, tolerance):
        """Should work with 4 GPUs."""
        torch.manual_seed(42)
        logits = torch.randn(16, 200)
        labels = torch.randint(0, 200, (16,))
        expected = F.cross_entropy(logits, labels)

        shards = list(logits.chunk(4, dim=-1))
        result = vocab_parallel_cross_entropy(shards, labels)
        assert torch.allclose(result, expected, **tolerance)

    def test_eight_gpus(self, tolerance):
        """Should work with 8 GPUs."""
        torch.manual_seed(42)
        logits = torch.randn(8, 800)
        labels = torch.randint(0, 800, (8,))
        expected = F.cross_entropy(logits, labels)

        shards = list(logits.chunk(8, dim=-1))
        result = vocab_parallel_cross_entropy(shards, labels)
        assert torch.allclose(result, expected, **tolerance)


class TestEstimateMemorySavings:
    """Tests for estimate_memory_savings."""

    def test_correct_arithmetic(self):
        """Should compute correct byte counts."""
        result = estimate_memory_savings(
            batch_seq_len=1024, vocab_size=50000, num_gpus=4, dtype_bytes=2
        )
        assert result["naive_bytes_per_gpu"] == 1024 * 50000 * 2
        assert result["parallel_bytes_per_gpu"] == 1024 * 12500 * 2
        assert result["naive_total_bytes"] == 1024 * 50000 * 2 * 4
        assert result["parallel_total_bytes"] == 1024 * 12500 * 2 * 4

    def test_savings_ratio_equals_num_gpus(self):
        """Savings ratio should equal num_gpus."""
        for num_gpus in [2, 4, 8]:
            result = estimate_memory_savings(
                batch_seq_len=512, vocab_size=32000, num_gpus=num_gpus
            )
            assert result["savings_ratio"] == num_gpus

    def test_dict_keys(self):
        """Should return all expected keys."""
        result = estimate_memory_savings(256, 10000, 2)
        expected_keys = {
            "naive_bytes_per_gpu",
            "parallel_bytes_per_gpu",
            "savings_ratio",
            "naive_total_bytes",
            "parallel_total_bytes",
        }
        assert set(result.keys()) == expected_keys

    def test_default_dtype(self):
        """Default dtype_bytes should be 4 (float32)."""
        result = estimate_memory_savings(100, 1000, 2)
        assert result["naive_bytes_per_gpu"] == 100 * 1000 * 4

    def test_large_vocab(self):
        """Should handle large vocab sizes typical of LLMs."""
        result = estimate_memory_savings(
            batch_seq_len=2048, vocab_size=128000, num_gpus=8, dtype_bytes=2
        )
        assert result["naive_bytes_per_gpu"] == 2048 * 128000 * 2
        assert result["parallel_bytes_per_gpu"] == 2048 * 16000 * 2
        assert result["savings_ratio"] == 8
