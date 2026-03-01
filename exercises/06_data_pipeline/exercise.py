"""
Exercise 06: Data Pipeline
==========================

Implement the data preprocessing utilities that feed tokens into a transformer.
These functions handle the critical gap between raw token sequences and what
the model actually consumes during training and inference.

Understanding data pipelines is essential for:
- Correctly batching variable-length sequences (padding, truncation)
- Building attention masks that prevent attending to padding or future tokens
- Setting up causal language modeling with shifted labels
- Debugging silent training bugs (wrong mask shape, labels not shifted, etc.)

Key concepts:
- Padding: making sequences the same length within a batch
- Attention mask: telling the model which tokens are real vs padding
- Causal mask: preventing attention to future positions (autoregressive)
- Shifted labels: for next-token prediction, labels = inputs shifted by 1

Dependencies: torch
"""

import torch
from typing import Optional


def pad_sequences(
    sequences: list[torch.Tensor],
    pad_value: int = 0,
    max_len: Optional[int] = None,
) -> torch.Tensor:
    """Pad variable-length sequences to the same length.

    Given a list of 1-D tensors of different lengths, pad them so they can
    be stacked into a single 2-D tensor.

    If max_len is provided:
        - Sequences longer than max_len are TRUNCATED (keep first max_len tokens)
        - Sequences shorter than max_len are padded
    If max_len is None:
        - Use the length of the longest sequence

    Padding is applied on the RIGHT (end of sequence).

    Example:
        sequences = [tensor([1, 2, 3]), tensor([4, 5])]
        pad_sequences(sequences) -> tensor([[1, 2, 3],
                                            [4, 5, 0]])

    Args:
        sequences: List of 1-D tensors with variable lengths.
        pad_value: Value to use for padding (typically 0 for pad token).
        max_len: Optional maximum length. If None, use longest sequence length.

    Returns:
        Padded tensor of shape (batch_size, padded_length).
    """
    if max_len is None:
        max_len = max(len(t) for t in sequences)
    # truncate or pad each tensor
    B = len(sequences)
    padded = torch.full((B, max_len), pad_value, dtype=sequences[0].dtype)
    for i, t in enumerate(sequences):
        sz = min(len(t), max_len)
        padded[i][:sz] = t[:sz]
    return padded


def create_attention_mask(
    input_ids: torch.Tensor,
    pad_token_id: int = 0,
) -> torch.Tensor:
    """Create a binary attention mask from input IDs.

    The mask indicates which tokens are real (1) and which are padding (0).
    This is used to prevent the model from attending to padding tokens.

    Convention:
        - 1 = real token (attend to this)
        - 0 = padding token (ignore this)

    Example:
        input_ids = tensor([[5, 3, 0, 0],
                            [1, 2, 7, 0]])
        create_attention_mask(input_ids) -> tensor([[1, 1, 0, 0],
                                                    [1, 1, 1, 0]])

    Args:
        input_ids: Token IDs tensor. Shape: (batch_size, seq_len)
        pad_token_id: The ID used for padding tokens. Default: 0.

    Returns:
        Binary mask of same shape as input_ids. dtype should be torch.long.
    """
    return torch.where(input_ids == pad_token_id, 0, 1)


def create_causal_mask(seq_len: int) -> torch.Tensor:
    """Create a causal (autoregressive) attention mask.

    Returns a lower-triangular boolean mask of shape (seq_len, seq_len).
    Position (i, j) is True if position i can attend to position j,
    meaning j <= i (can only attend to current and past positions).

    Example (seq_len=4):
        tensor([[ True, False, False, False],
                [ True,  True, False, False],
                [ True,  True,  True, False],
                [ True,  True,  True,  True]])

    This mask is used in decoder self-attention to prevent tokens from
    "seeing the future" during training.

    Hint: torch.tril can create a lower-triangular matrix.

    Args:
        seq_len: Length of the sequence.

    Returns:
        Boolean tensor of shape (seq_len, seq_len). True = attend, False = mask.
    """
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))


def collate_fn(
    batch: list[dict],
    pad_token_id: int = 0,
) -> dict:
    """Collate a batch of examples into padded tensors.

    This is a custom collate function for a DataLoader. It takes a list of
    individual examples (each a dict) and produces a batched dict with
    padded tensors and attention masks.

    Each example dict contains:
        - 'input_ids': 1-D tensor of token IDs (required)
        - 'labels': 1-D tensor of label IDs (optional)

    The function should:
        1. Extract all 'input_ids' tensors and pad them using pad_sequences
        2. Create an attention mask using create_attention_mask
        3. If 'labels' are present in ANY example, pad them too (using -100
           as the pad value so CrossEntropyLoss ignores padding positions)
        4. Return a dict with 'input_ids', 'attention_mask', and optionally 'labels'

    Args:
        batch: List of dicts, each with 'input_ids' and optionally 'labels'.
        pad_token_id: ID used for padding input_ids. Default: 0.

    Returns:
        Dict with:
            'input_ids': (batch_size, max_seq_len) padded tensor
            'attention_mask': (batch_size, max_seq_len) binary mask
            'labels': (batch_size, max_seq_len) padded tensor (only if present in input)
    """
    batch_size = len(batch)
    input_ids = [b['input_ids'] for b in batch]
    input_padded = pad_sequences(input_ids, pad_value=pad_token_id) # B,T
    label_padded = None
    if 'labels' in batch[0]:
        labels = [b['labels'] for b in batch]
        label_padded = pad_sequences(labels, pad_value=-100) #B,T
    max_seq_len = input_padded.shape[1]
    attention_mask = create_attention_mask(input_padded, pad_token_id=pad_token_id)
    result =  {
        'input_ids': input_padded,
        'attention_mask': attention_mask,
    }
    if label_padded is not None:
        result['labels'] = label_padded
    return result



def create_shifted_labels(
    input_ids: torch.Tensor,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create shifted inputs and labels for causal language modeling.

    For next-token prediction, we train the model to predict each token
    from all previous tokens. This requires shifting:
        - inputs  = input_ids[:, :-1]  (all tokens except the last)
        - labels  = input_ids[:, 1:]   (all tokens except the first)

    Additionally, any position where the LABEL is a padding token should
    be replaced with ignore_index (-100), so the loss function ignores
    those positions.

    Example:
        input_ids = tensor([[5, 3, 7, 0, 0]])  # pad_token_id = 0
        inputs -> tensor([[5, 3, 7, 0]])
        labels -> tensor([[3, 7, -100, -100]])

    Note: The last two positions in labels become -100 because tokens
    0 (padding) at positions 3 and 4 in the original get shifted into
    label positions 2 and 3.

    Args:
        input_ids: Token IDs. Shape: (batch_size, seq_len)
        pad_token_id: The padding token ID to detect. Default: 0.
        ignore_index: Value to replace padding labels with. Default: -100.

    Returns:
        Tuple of (inputs, labels):
            inputs: (batch_size, seq_len - 1)
            labels: (batch_size, seq_len - 1) with padding positions set to ignore_index
    """
    inputs, labels = input_ids[:, :-1], input_ids[:, 1:]
    labels = torch.where(labels == pad_token_id, ignore_index, labels)
    return inputs, labels

