"""
Solution 06: Data Pipeline
"""

import torch
from typing import Optional


def pad_sequences(
    sequences: list[torch.Tensor],
    pad_value: int = 0,
    max_len: Optional[int] = None,
) -> torch.Tensor:
    """Pad variable-length sequences to the same length."""
    if max_len is None:
        max_len = max(seq.size(0) for seq in sequences)

    batch_size = len(sequences)
    padded = torch.full((batch_size, max_len), pad_value, dtype=sequences[0].dtype)

    for i, seq in enumerate(sequences):
        length = min(seq.size(0), max_len)
        padded[i, :length] = seq[:length]

    return padded


def create_attention_mask(
    input_ids: torch.Tensor,
    pad_token_id: int = 0,
) -> torch.Tensor:
    """Create a binary attention mask from input IDs."""
    return (input_ids != pad_token_id).long()


def create_causal_mask(seq_len: int) -> torch.Tensor:
    """Create a causal (autoregressive) attention mask."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))


def collate_fn(
    batch: list[dict],
    pad_token_id: int = 0,
) -> dict:
    """Collate a batch of examples into padded tensors."""
    input_ids_list = [example["input_ids"] for example in batch]
    padded_input_ids = pad_sequences(input_ids_list, pad_value=pad_token_id)
    attention_mask = create_attention_mask(padded_input_ids, pad_token_id=pad_token_id)

    result = {
        "input_ids": padded_input_ids,
        "attention_mask": attention_mask,
    }

    # Check if any example has labels
    has_labels = any("labels" in example for example in batch)
    if has_labels:
        labels_list = [example["labels"] for example in batch]
        padded_labels = pad_sequences(labels_list, pad_value=-100)
        result["labels"] = padded_labels

    return result


def create_shifted_labels(
    input_ids: torch.Tensor,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create shifted inputs and labels for causal language modeling."""
    # Shift: inputs = all but last, labels = all but first
    inputs = input_ids[:, :-1]
    labels = input_ids[:, 1:].clone()

    # Replace padding positions in labels with ignore_index
    labels[labels == pad_token_id] = ignore_index

    return inputs, labels
