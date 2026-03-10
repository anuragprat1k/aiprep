"""
Tests for Exercise 27: Distributed Vocab Parallel Cross Entropy

Tests real torch.distributed vocab-parallel cross-entropy against naive
(all-gathered) cross-entropy.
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

WORLD_SIZE = 2


def _load_mod():
    return _import_exercise("27_dist_vocab_parallel_ce")


# ---------------------------------------------------------------------------
# Worker functions — import exercise inside each for spawn compatibility
# ---------------------------------------------------------------------------

def _lse_worker(rank, world_size, port, results, full_logits):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        shards = full_logits.chunk(world_size, dim=-1)
        local = shards[rank].contiguous()
        out = mod.vocab_parallel_log_sum_exp(local, group)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _target_worker(rank, world_size, port, results, full_logits, labels):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        shards = full_logits.chunk(world_size, dim=-1)
        local = shards[rank].contiguous()
        shard_size = local.shape[-1]
        vocab_start = rank * shard_size
        out = mod.vocab_parallel_target_logits(local, labels, vocab_start, shard_size, group)
        results[rank] = out.clone()
    finally:
        teardown_dist()


def _ce_worker(rank, world_size, port, results, full_logits, labels, ignore_index):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        group = typing.cast(dist.ProcessGroup, dist.new_group(list(range(world_size))))
        shards = full_logits.chunk(world_size, dim=-1)
        local = shards[rank].contiguous()
        shard_size = local.shape[-1]
        vocab_start = rank * shard_size
        out = mod.vocab_parallel_cross_entropy(local, labels, vocab_start, shard_size, group, ignore_index)
        results[rank] = out.clone()
    finally:
        teardown_dist()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestVocabParallelLogSumExp:
    """Tests for vocab_parallel_log_sum_exp with real dist."""

    def test_matches_torch_logsumexp(self):
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        expected = torch.logsumexp(logits, dim=-1)
        results = run_workers(_lse_worker, WORLD_SIZE, full_logits=logits)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected, atol=1e-5), (
                f"Rank {rank} mismatch"
            )

    def test_large_values(self):
        torch.manual_seed(42)
        logits = torch.randn(4, 50) * 500 + 1000
        expected = torch.logsumexp(logits, dim=-1)
        results = run_workers(_lse_worker, WORLD_SIZE, full_logits=logits)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected, atol=1e-4)

    def test_identical_across_ranks(self):
        torch.manual_seed(42)
        logits = torch.randn(16, 200)
        results = run_workers(_lse_worker, WORLD_SIZE, full_logits=logits)
        assert torch.allclose(results[0], results[1], atol=1e-6)


class TestVocabParallelTargetLogits:
    """Tests for vocab_parallel_target_logits with real dist."""

    def test_correct_extraction(self):
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        expected = logits[torch.arange(8), labels]
        results = run_workers(_target_worker, WORLD_SIZE, full_logits=logits, labels=labels)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected, atol=1e-5)

    def test_labels_in_different_shards(self):
        torch.manual_seed(42)
        logits = torch.randn(4, 20)
        labels = torch.tensor([2, 15, 7, 18])
        expected = logits[torch.arange(4), labels]
        results = run_workers(_target_worker, WORLD_SIZE, full_logits=logits, labels=labels)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected, atol=1e-5)

    def test_identical_across_ranks(self):
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        results = run_workers(_target_worker, WORLD_SIZE, full_logits=logits, labels=labels)
        assert torch.allclose(results[0], results[1], atol=1e-6)


class TestVocabParallelCrossEntropy:
    """Tests for vocab_parallel_cross_entropy with real dist."""

    def test_matches_pytorch_ce(self):
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        expected = F.cross_entropy(logits, labels)
        results = run_workers(_ce_worker, WORLD_SIZE,
                              full_logits=logits, labels=labels, ignore_index=-100)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected, atol=1e-5)

    def test_with_ignore_index(self):
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        labels[0] = -100
        labels[3] = -100
        expected = F.cross_entropy(logits, labels, ignore_index=-100)
        results = run_workers(_ce_worker, WORLD_SIZE,
                              full_logits=logits, labels=labels, ignore_index=-100)
        for rank in range(WORLD_SIZE):
            assert torch.allclose(results[rank], expected, atol=1e-5)

    def test_four_way_sharding(self):
        torch.manual_seed(42)
        logits = torch.randn(16, 200)
        labels = torch.randint(0, 200, (16,))
        expected = F.cross_entropy(logits, labels)
        results = run_workers(_ce_worker, 4,
                              full_logits=logits, labels=labels, ignore_index=-100)
        for rank in range(4):
            assert torch.allclose(results[rank], expected, atol=1e-5)

    def test_identical_across_ranks(self):
        torch.manual_seed(42)
        logits = torch.randn(8, 100)
        labels = torch.randint(0, 100, (8,))
        results = run_workers(_ce_worker, WORLD_SIZE,
                              full_logits=logits, labels=labels, ignore_index=-100)
        assert torch.allclose(results[0], results[1], atol=1e-6)

    def test_scalar_output(self):
        torch.manual_seed(42)
        logits = torch.randn(4, 20)
        labels = torch.randint(0, 20, (4,))
        results = run_workers(_ce_worker, WORLD_SIZE,
                              full_logits=logits, labels=labels, ignore_index=-100)
        for rank in range(WORLD_SIZE):
            assert results[rank].dim() == 0
