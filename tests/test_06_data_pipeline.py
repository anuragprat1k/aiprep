"""
Tests for Exercise 06: Data Pipeline

Tests verify padding, masking, collation, and label shifting produce
correct shapes and values.
"""

import pytest
import torch
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("06_data_pipeline")
pad_sequences = _mod.pad_sequences
create_attention_mask = _mod.create_attention_mask
create_causal_mask = _mod.create_causal_mask
collate_fn = _mod.collate_fn
create_shifted_labels = _mod.create_shifted_labels


# ============================================================================
# Pad Sequences Tests
# ============================================================================


class TestPadSequences:
    """Tests for pad_sequences."""

    def test_basic_padding(self):
        """Should pad shorter sequences with pad_value."""
        sequences = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
        result = pad_sequences(sequences)
        expected = torch.tensor([[1, 2, 3], [4, 5, 0]])
        assert torch.equal(result, expected)

    def test_output_shape(self):
        """Output shape should be (batch_size, max_seq_len)."""
        sequences = [
            torch.tensor([1, 2, 3, 4]),
            torch.tensor([5]),
            torch.tensor([6, 7]),
        ]
        result = pad_sequences(sequences)
        assert result.shape == (3, 4)

    def test_same_length_no_padding(self):
        """If all sequences have the same length, no padding should be added."""
        sequences = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])]
        result = pad_sequences(sequences)
        expected = torch.tensor([[1, 2, 3], [4, 5, 6]])
        assert torch.equal(result, expected)

    def test_custom_pad_value(self):
        """Should use the specified pad_value."""
        sequences = [torch.tensor([1, 2]), torch.tensor([3])]
        result = pad_sequences(sequences, pad_value=99)
        expected = torch.tensor([[1, 2], [3, 99]])
        assert torch.equal(result, expected)

    def test_max_len_truncation(self):
        """Should truncate sequences longer than max_len."""
        sequences = [torch.tensor([1, 2, 3, 4, 5])]
        result = pad_sequences(sequences, max_len=3)
        expected = torch.tensor([[1, 2, 3]])
        assert torch.equal(result, expected)

    def test_max_len_padding(self):
        """Should pad to max_len even if shorter than longest sequence."""
        sequences = [torch.tensor([1, 2])]
        result = pad_sequences(sequences, max_len=5)
        expected = torch.tensor([[1, 2, 0, 0, 0]])
        assert torch.equal(result, expected)

    def test_max_len_mixed(self):
        """max_len should truncate long and pad short sequences."""
        sequences = [
            torch.tensor([1, 2, 3, 4, 5]),  # will be truncated
            torch.tensor([6]),                # will be padded
        ]
        result = pad_sequences(sequences, max_len=3)
        expected = torch.tensor([[1, 2, 3], [6, 0, 0]])
        assert torch.equal(result, expected)

    def test_single_sequence(self):
        """Should handle a single sequence."""
        sequences = [torch.tensor([1, 2, 3])]
        result = pad_sequences(sequences)
        expected = torch.tensor([[1, 2, 3]])
        assert torch.equal(result, expected)

    def test_preserves_dtype(self):
        """Output should have same dtype as input sequences."""
        sequences = [torch.tensor([1, 2], dtype=torch.long)]
        result = pad_sequences(sequences)
        assert result.dtype == torch.long


# ============================================================================
# Create Attention Mask Tests
# ============================================================================


class TestCreateAttentionMask:
    """Tests for create_attention_mask."""

    def test_basic_mask(self):
        """1 for real tokens, 0 for padding."""
        input_ids = torch.tensor([[5, 3, 0, 0], [1, 2, 7, 0]])
        mask = create_attention_mask(input_ids)
        expected = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
        assert torch.equal(mask, expected)

    def test_no_padding(self):
        """All 1s when no padding is present."""
        input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        mask = create_attention_mask(input_ids)
        expected = torch.ones(2, 3, dtype=torch.long)
        assert torch.equal(mask, expected)

    def test_all_padding(self):
        """All 0s when everything is padding."""
        input_ids = torch.tensor([[0, 0, 0]])
        mask = create_attention_mask(input_ids)
        expected = torch.zeros(1, 3, dtype=torch.long)
        assert torch.equal(mask, expected)

    def test_custom_pad_token(self):
        """Should work with non-zero pad token ID."""
        input_ids = torch.tensor([[5, 3, 1, 1]])
        mask = create_attention_mask(input_ids, pad_token_id=1)
        expected = torch.tensor([[1, 1, 0, 0]])
        assert torch.equal(mask, expected)

    def test_output_shape(self):
        """Mask should have same shape as input_ids."""
        input_ids = torch.tensor([[1, 2, 0], [3, 0, 0]])
        mask = create_attention_mask(input_ids)
        assert mask.shape == input_ids.shape

    def test_output_dtype(self):
        """Mask should be torch.long."""
        input_ids = torch.tensor([[1, 2, 0]])
        mask = create_attention_mask(input_ids)
        assert mask.dtype == torch.long


# ============================================================================
# Create Causal Mask Tests
# ============================================================================


class TestCreateCausalMask:
    """Tests for create_causal_mask."""

    def test_basic_shape(self):
        """Mask should be (seq_len, seq_len)."""
        mask = create_causal_mask(4)
        assert mask.shape == (4, 4)

    def test_lower_triangular(self):
        """Mask should be lower-triangular."""
        mask = create_causal_mask(4)
        expected = torch.tensor([
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ])
        assert torch.equal(mask, expected)

    def test_first_row(self):
        """First position can only attend to itself."""
        mask = create_causal_mask(5)
        assert mask[0, 0] == True
        assert mask[0, 1:].sum() == 0

    def test_last_row(self):
        """Last position can attend to all positions."""
        mask = create_causal_mask(5)
        assert mask[-1].all()

    def test_diagonal_all_true(self):
        """Diagonal should be all True (each position attends to itself)."""
        mask = create_causal_mask(6)
        assert torch.diagonal(mask).all()

    def test_above_diagonal_all_false(self):
        """Everything above diagonal should be False (no future attention)."""
        mask = create_causal_mask(5)
        for i in range(5):
            for j in range(i + 1, 5):
                assert mask[i, j] == False

    def test_boolean_dtype(self):
        """Mask should be boolean."""
        mask = create_causal_mask(3)
        assert mask.dtype == torch.bool

    def test_size_one(self):
        """Should handle seq_len=1."""
        mask = create_causal_mask(1)
        assert mask.shape == (1, 1)
        assert mask[0, 0] == True


# ============================================================================
# Collate Function Tests
# ============================================================================


class TestCollateFn:
    """Tests for collate_fn."""

    def test_basic_collation(self):
        """Should pad input_ids and create attention_mask."""
        batch = [
            {"input_ids": torch.tensor([1, 2, 3])},
            {"input_ids": torch.tensor([4, 5])},
        ]
        result = collate_fn(batch)

        assert "input_ids" in result
        assert "attention_mask" in result
        assert result["input_ids"].shape == (2, 3)
        assert result["attention_mask"].shape == (2, 3)

    def test_padding_values(self):
        """Padding should use pad_token_id."""
        batch = [
            {"input_ids": torch.tensor([1, 2, 3])},
            {"input_ids": torch.tensor([4, 5])},
        ]
        result = collate_fn(batch, pad_token_id=0)

        expected_ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
        expected_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
        assert torch.equal(result["input_ids"], expected_ids)
        assert torch.equal(result["attention_mask"], expected_mask)

    def test_with_labels(self):
        """Should pad labels with -100 when present."""
        batch = [
            {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([2, 3, 4])},
            {"input_ids": torch.tensor([5, 6]), "labels": torch.tensor([6, 7])},
        ]
        result = collate_fn(batch)

        assert "labels" in result
        expected_labels = torch.tensor([[2, 3, 4], [6, 7, -100]])
        assert torch.equal(result["labels"], expected_labels)

    def test_no_labels(self):
        """Should not include 'labels' key if no examples have labels."""
        batch = [
            {"input_ids": torch.tensor([1, 2])},
            {"input_ids": torch.tensor([3, 4, 5])},
        ]
        result = collate_fn(batch)
        assert "labels" not in result

    def test_single_example(self):
        """Should handle a batch of size 1."""
        batch = [{"input_ids": torch.tensor([10, 20, 30])}]
        result = collate_fn(batch)
        assert result["input_ids"].shape == (1, 3)

    def test_custom_pad_token(self):
        """Should respect custom pad_token_id."""
        batch = [
            {"input_ids": torch.tensor([1, 2])},
            {"input_ids": torch.tensor([3])},
        ]
        result = collate_fn(batch, pad_token_id=99)
        expected_ids = torch.tensor([[1, 2], [3, 99]])
        assert torch.equal(result["input_ids"], expected_ids)


# ============================================================================
# Create Shifted Labels Tests
# ============================================================================


class TestCreateShiftedLabels:
    """Tests for create_shifted_labels."""

    def test_basic_shift(self):
        """Inputs should be [:-1], labels should be [1:]."""
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        inputs, labels = create_shifted_labels(input_ids)

        assert torch.equal(inputs, torch.tensor([[1, 2, 3, 4]]))
        assert torch.equal(labels, torch.tensor([[2, 3, 4, 5]]))

    def test_output_shapes(self):
        """Outputs should each be (batch_size, seq_len - 1)."""
        input_ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        inputs, labels = create_shifted_labels(input_ids)

        assert inputs.shape == (2, 4)
        assert labels.shape == (2, 4)

    def test_padding_replaced_with_ignore_index(self):
        """Padding positions in labels should be replaced with ignore_index."""
        input_ids = torch.tensor([[5, 3, 7, 0, 0]])
        inputs, labels = create_shifted_labels(input_ids)

        # labels from [3, 7, 0, 0] with 0 -> -100
        expected_labels = torch.tensor([[3, 7, -100, -100]])
        assert torch.equal(labels, expected_labels)

    def test_inputs_unmodified(self):
        """Input values should not be modified (even padding in inputs is kept)."""
        input_ids = torch.tensor([[5, 3, 0, 0]])
        inputs, labels = create_shifted_labels(input_ids)

        expected_inputs = torch.tensor([[5, 3, 0]])
        assert torch.equal(inputs, expected_inputs)

    def test_custom_pad_token(self):
        """Should work with custom pad_token_id."""
        input_ids = torch.tensor([[5, 3, 1, 1]])
        inputs, labels = create_shifted_labels(input_ids, pad_token_id=1)

        expected_labels = torch.tensor([[3, -100, -100]])
        assert torch.equal(labels, expected_labels)

    def test_custom_ignore_index(self):
        """Should use custom ignore_index."""
        input_ids = torch.tensor([[5, 3, 0]])
        inputs, labels = create_shifted_labels(input_ids, ignore_index=-1)

        expected_labels = torch.tensor([[3, -1]])
        assert torch.equal(labels, expected_labels)

    def test_no_padding(self):
        """If no padding, labels should be unchanged (just shifted)."""
        input_ids = torch.tensor([[1, 2, 3, 4]])
        inputs, labels = create_shifted_labels(input_ids)

        assert torch.equal(labels, torch.tensor([[2, 3, 4]]))

    def test_batch(self):
        """Should handle batched input correctly."""
        input_ids = torch.tensor([
            [1, 2, 3, 0, 0],
            [4, 5, 6, 7, 0],
        ])
        inputs, labels = create_shifted_labels(input_ids)

        expected_inputs = torch.tensor([
            [1, 2, 3, 0],
            [4, 5, 6, 7],
        ])
        expected_labels = torch.tensor([
            [2, 3, -100, -100],
            [5, 6, 7, -100],
        ])
        assert torch.equal(inputs, expected_inputs)
        assert torch.equal(labels, expected_labels)
