"""
Tests for Exercise 16: Sequence Packing
"""

import pytest
import torch
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("16_sequence_packing")
pack_sequences = _mod.pack_sequences
create_packing_attention_mask = _mod.create_packing_attention_mask
create_packing_position_ids = _mod.create_packing_position_ids
compute_packing_efficiency = _mod.compute_packing_efficiency


class TestPackSequences:
    """Tests for pack_sequences."""

    def test_single_sequence(self):
        """Single sequence that fits in one row."""
        seqs = [[1, 2, 3]]
        packed, seq_ids = pack_sequences(seqs, max_seq_len=5)
        assert packed.shape[1] == 5
        assert packed[0, 0].item() == 1
        assert packed[0, 1].item() == 2
        assert packed[0, 2].item() == 3

    def test_packing_two_short_sequences(self):
        """Two short sequences should pack into one row."""
        seqs = [[1, 2], [3, 4]]
        packed, seq_ids = pack_sequences(seqs, max_seq_len=6)
        assert packed.shape[0] == 1  # single row
        # Both sequences present
        assert 1 in packed[0].tolist()
        assert 3 in packed[0].tolist()

    def test_overflow_to_new_row(self):
        """Sequences that don't fit should overflow to a new row."""
        seqs = [[1, 2, 3], [4, 5, 6]]
        packed, seq_ids = pack_sequences(seqs, max_seq_len=4)
        assert packed.shape[0] == 2  # two rows needed

    def test_padding(self):
        """Remaining space should be padded."""
        seqs = [[1, 2]]
        packed, seq_ids = pack_sequences(seqs, max_seq_len=5, pad_token_id=0)
        assert packed[0, 2].item() == 0  # padding
        assert packed[0, 3].item() == 0
        assert packed[0, 4].item() == 0

    def test_sequence_ids_shape(self):
        """sequence_ids should have same shape as packed_ids."""
        seqs = [[1, 2], [3, 4]]
        packed, seq_ids = pack_sequences(seqs, max_seq_len=6)
        assert seq_ids.shape == packed.shape

    def test_sequence_ids_padding_is_minus_one(self):
        """Padding positions should have sequence_id = -1."""
        seqs = [[1, 2]]
        packed, seq_ids = pack_sequences(seqs, max_seq_len=5)
        # Positions 2, 3, 4 should be -1
        assert (seq_ids[0, 2:] == -1).all()

    def test_sequence_ids_distinct_per_subsequence(self):
        """Different sub-sequences in same row should have different IDs."""
        seqs = [[1, 2], [3, 4]]
        packed, seq_ids = pack_sequences(seqs, max_seq_len=6)
        # First two positions should be 0, next two should be 1
        ids_list = seq_ids[0].tolist()
        non_padding = [x for x in ids_list if x != -1]
        assert len(set(non_padding)) >= 2  # at least 2 distinct sequence IDs


class TestCreatePackingAttentionMask:
    """Tests for create_packing_attention_mask."""

    def test_shape(self):
        """Mask should be (batch, seq_len, seq_len)."""
        seq_ids = torch.tensor([[0, 0, 1, 1, -1]])
        mask = create_packing_attention_mask(seq_ids)
        assert mask.shape == (1, 5, 5)

    def test_block_diagonal(self):
        """Tokens in same sub-sequence attend to each other, not to others."""
        seq_ids = torch.tensor([[0, 0, 1, 1, -1]])
        mask = create_packing_attention_mask(seq_ids)
        # Seq 0 positions (0,1) attend to each other
        assert mask[0, 0, 0].item() is True
        assert mask[0, 0, 1].item() is True
        assert mask[0, 1, 0].item() is True
        # Seq 0 does NOT attend to seq 1
        assert mask[0, 0, 2].item() is False
        assert mask[0, 0, 3].item() is False

    def test_padding_masked(self):
        """Padding positions should not attend to anything."""
        seq_ids = torch.tensor([[0, 0, -1, -1]])
        mask = create_packing_attention_mask(seq_ids)
        assert mask[0, 2, :].sum().item() == 0  # padding row all False
        assert mask[0, 3, :].sum().item() == 0
        assert mask[0, :, 2].sum().item() == 0  # padding col all False

    def test_single_sequence(self):
        """Single sequence should have full attention within its tokens."""
        seq_ids = torch.tensor([[0, 0, 0, -1]])
        mask = create_packing_attention_mask(seq_ids)
        # 3x3 block of True for the sequence
        assert mask[0, :3, :3].all()

    def test_boolean_dtype(self):
        """Mask should be boolean."""
        seq_ids = torch.tensor([[0, 0, 1]])
        mask = create_packing_attention_mask(seq_ids)
        assert mask.dtype == torch.bool


class TestCreatePackingPositionIds:
    """Tests for create_packing_position_ids."""

    def test_basic(self):
        """Position IDs should reset for each sub-sequence."""
        seq_ids = torch.tensor([[0, 0, 0, 1, 1, -1]])
        pos_ids = create_packing_position_ids(seq_ids)
        assert pos_ids[0, 0].item() == 0
        assert pos_ids[0, 1].item() == 1
        assert pos_ids[0, 2].item() == 2
        assert pos_ids[0, 3].item() == 0  # reset for seq 1
        assert pos_ids[0, 4].item() == 1

    def test_shape(self):
        """Position IDs should have same shape as input."""
        seq_ids = torch.tensor([[0, 0, 1, -1], [0, 0, 0, -1]])
        pos_ids = create_packing_position_ids(seq_ids)
        assert pos_ids.shape == seq_ids.shape

    def test_padding_gets_zero(self):
        """Padding positions should get position 0."""
        seq_ids = torch.tensor([[0, 0, -1, -1]])
        pos_ids = create_packing_position_ids(seq_ids)
        assert pos_ids[0, 2].item() == 0
        assert pos_ids[0, 3].item() == 0

    def test_single_sequence_per_row(self):
        """Single sequence should get sequential positions."""
        seq_ids = torch.tensor([[0, 0, 0, 0]])
        pos_ids = create_packing_position_ids(seq_ids)
        expected = torch.tensor([[0, 1, 2, 3]])
        assert torch.equal(pos_ids, expected)

    def test_dtype_long(self):
        """Position IDs should be long dtype."""
        seq_ids = torch.tensor([[0, 0, 1, -1]])
        pos_ids = create_packing_position_ids(seq_ids)
        assert pos_ids.dtype == torch.long


class TestComputePackingEfficiency:
    """Tests for compute_packing_efficiency."""

    def test_perfect_packing(self):
        """If all slots are filled, efficiency should be 1.0."""
        seqs = [[1, 2, 3, 4, 5]]
        result = compute_packing_efficiency(seqs, max_seq_len=5, num_packed_rows=1)
        assert result["packing_efficiency"] == 1.0
        assert result["padding_tokens"] == 0

    def test_half_utilized(self):
        """Half the slots used should give 0.5 efficiency."""
        seqs = [[1, 2, 3, 4, 5]]
        result = compute_packing_efficiency(seqs, max_seq_len=10, num_packed_rows=1)
        assert result["packing_efficiency"] == 0.5
        assert result["padding_tokens"] == 5

    def test_speedup_calculation(self):
        """Speedup should be naive_rows / num_packed_rows."""
        seqs = [[1, 2], [3, 4], [5, 6], [7, 8]]
        result = compute_packing_efficiency(seqs, max_seq_len=10, num_packed_rows=2)
        assert result["naive_rows"] == 4
        assert result["speedup"] == 2.0

    def test_all_keys_present(self):
        """Should return all expected keys."""
        seqs = [[1, 2]]
        result = compute_packing_efficiency(seqs, max_seq_len=5, num_packed_rows=1)
        expected_keys = {"total_tokens", "total_slots", "padding_tokens",
                        "packing_efficiency", "naive_rows", "speedup"}
        assert set(result.keys()) == expected_keys

    def test_total_tokens(self):
        """total_tokens should be sum of sequence lengths."""
        seqs = [[1, 2, 3], [4, 5]]
        result = compute_packing_efficiency(seqs, max_seq_len=10, num_packed_rows=1)
        assert result["total_tokens"] == 5
