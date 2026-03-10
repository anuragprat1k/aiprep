"""
Tests for Exercise 26: Distributed Mesh & Loss

Tests process group creation and distributed loss computation across DP×CP meshes.
"""

import os
import sys

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.dist_test_utils import setup_dist, teardown_dist, run_workers
from tests.conftest import _import_exercise

import random

# ---------------------------------------------------------------------------
# Test constants (same as interview file)
# ---------------------------------------------------------------------------
VOCAB_SIZE = 16
HIDDEN_DIM = 8
BATCH_SIZE = 4
SEQ_LEN = 16
IGNORE_INDEX = -100


def _load_mod():
    return _import_exercise("26_dist_mesh_loss")


class SimpleMLP(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def _make_test_data(dp_size, ignore_fraction):
    model = SimpleMLP(VOCAB_SIZE, HIDDEN_DIM)
    model_state = model.state_dict()
    all_input_ids = {}
    all_labels = {}
    for dp_rank in range(dp_size):
        ids = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
        labs = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
        if ignore_fraction > 0:
            mask = torch.rand(BATCH_SIZE, SEQ_LEN) < ignore_fraction
            labs[mask] = IGNORE_INDEX
        all_input_ids[dp_rank] = ids
        all_labels[dp_rank] = labs
    return model_state, all_input_ids, all_labels


def _mesh_group_worker(rank, world_size, port, results, dp_size, cp_size):
    """Module-level worker for testing create_mesh_groups."""
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        dp_group, cp_group, dp_rank, cp_rank = mod.create_mesh_groups(
            rank, world_size, dp_size, cp_size
        )
        results[rank] = {
            "dp_rank": dp_rank,
            "cp_rank": cp_rank,
        }
    finally:
        teardown_dist()


def _loss_worker(rank, world_size, port, results,
                 dp_size, cp_size, model_state, all_input_ids, all_labels, ignore_index):
    setup_dist(rank, world_size, port)
    try:
        mod = _load_mod()
        dp_group, cp_group, dp_rank, cp_rank = mod.create_mesh_groups(
            rank, world_size, dp_size, cp_size
        )

        input_ids = all_input_ids[dp_rank]
        labels = all_labels[dp_rank]
        seq_len = input_ids.size(1)
        chunk_size = seq_len // cp_size
        local_ids = input_ids[:, cp_rank * chunk_size:(cp_rank + 1) * chunk_size]
        local_labels = labels[:, cp_rank * chunk_size:(cp_rank + 1) * chunk_size]

        model = SimpleMLP(VOCAB_SIZE, HIDDEN_DIM)
        model.load_state_dict(model_state)
        logits = model(local_ids)

        result = mod.compute_loss(
            logits=logits,
            labels=local_labels,
            ignore_index=ignore_index,
            dp_group=dp_group,
            cp_group=cp_group,
        )

        results[rank] = {
            "loss": result.loss.detach().clone(),
            "accuracy": result.accuracy.detach().clone(),
            "tokens_per_sequence": result.tokens_per_sequence.detach().clone(),
        }
    finally:
        teardown_dist()


def _run_loss_test(expected_loss, expected_acc, expected_tps,
                   dp_size=2, cp_size=2, ignore_fraction=0.0):
    from exercises.dist_test_utils import _get_mp_context
    import torch.multiprocessing as mp

    world_size = dp_size * cp_size
    torch.manual_seed(42)
    model_state, all_input_ids, all_labels = _make_test_data(dp_size, ignore_fraction)

    ctx = _get_mp_context()
    manager = mp.Manager()
    results = manager.dict()
    port = random.randint(29500, 29999)

    processes = []
    for rank in range(world_size):
        p = ctx.Process(
            target=_loss_worker,
            args=(rank, world_size, port, results,
                  dp_size, cp_size, model_state, all_input_ids, all_labels, IGNORE_INDEX),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    failed = [i for i, p in enumerate(processes) if p.exitcode != 0]
    if failed:
        manager.shutdown()
        raise RuntimeError(f"Workers {failed} failed")

    expected_loss_t = torch.tensor(expected_loss)
    expected_acc_t = torch.tensor(expected_acc)
    expected_tps_t = torch.tensor(expected_tps)

    for rank in range(world_size):
        r = results[rank]
        assert torch.allclose(r["loss"], expected_loss_t, atol=1e-5), (
            f"Rank {rank} loss: got {r['loss'].item():.6f}, expected {expected_loss}"
        )
        assert torch.allclose(r["accuracy"], expected_acc_t, atol=1e-5), (
            f"Rank {rank} accuracy: got {r['accuracy'].item():.6f}, expected {expected_acc}"
        )
        assert torch.allclose(r["tokens_per_sequence"], expected_tps_t, atol=1e-5), (
            f"Rank {rank} tps: got {r['tokens_per_sequence'].item():.6f}, expected {expected_tps}"
        )

    manager.shutdown()


# Pre-compute golden values using the same seed and model as the interview file
GOLDEN_VALUES = {
    "basic": (2.8513150215148926, 0.0703125, 16.0),
    "with_ignore": (2.8300654888153076, 0.0833333358168602, 12.0),
    "dp_only": (2.8513150215148926, 0.0703125, 16.0),
    "cp_only": (2.901954412460327, 0.0625, 16.0),
}


class TestCreateMeshGroups:
    """Tests for create_mesh_groups."""

    def test_2x2_mesh_ranks(self):
        """Test rank assignment in a 2x2 mesh."""
        results = run_workers(
            _mesh_group_worker, 4, dp_size=2, cp_size=2
        )
        assert results[0]["dp_rank"] == 0 and results[0]["cp_rank"] == 0
        assert results[1]["dp_rank"] == 0 and results[1]["cp_rank"] == 1
        assert results[2]["dp_rank"] == 1 and results[2]["cp_rank"] == 0
        assert results[3]["dp_rank"] == 1 and results[3]["cp_rank"] == 1


class TestComputeLoss:
    """Tests for compute_loss across various mesh configurations."""

    def test_basic_dp2_cp2(self):
        loss, acc, tps = GOLDEN_VALUES["basic"]
        _run_loss_test(loss, acc, tps, dp_size=2, cp_size=2, ignore_fraction=0.0)

    def test_with_ignore_tokens(self):
        loss, acc, tps = GOLDEN_VALUES["with_ignore"]
        _run_loss_test(loss, acc, tps, dp_size=2, cp_size=2, ignore_fraction=0.3)

    def test_dp_only(self):
        loss, acc, tps = GOLDEN_VALUES["dp_only"]
        _run_loss_test(loss, acc, tps, dp_size=2, cp_size=1, ignore_fraction=0.0)

    def test_cp_only(self):
        loss, acc, tps = GOLDEN_VALUES["cp_only"]
        _run_loss_test(loss, acc, tps, dp_size=1, cp_size=2, ignore_fraction=0.0)
