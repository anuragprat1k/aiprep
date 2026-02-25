"""
Exercise 16: Sequence Packing
==============================

Implement sequence packing to maximize GPU utilization during training.

WHY Sequence Packing matters:
    In standard training, each batch element is padded to the longest sequence
    length. If sequences vary widely in length, most tokens are padding — wasted
    compute. For example, if max_seq_len=2048 but most sequences are ~200 tokens,
    you waste ~90% of FLOPs on padding tokens.

    Sequence packing solves this by concatenating multiple shorter sequences into
    a single row of max_seq_len. A special attention mask ensures that tokens
    from different sequences don't attend to each other. This can improve
    training throughput by 2-5x for datasets with variable-length sequences.

    The key challenges are:
    1. Efficiently bin-packing sequences to minimize wasted space
    2. Creating correct block-diagonal attention masks
    3. Generating proper position IDs (reset per sub-sequence)

Dependencies: torch
"""

import torch
from typing import Optional


def pack_sequences(
    sequences: list[list[int]],
    max_seq_len: int,
    pad_token_id: int = 0,
    separator_token_id: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack variable-length sequences into fixed-length rows.

    Greedily pack sequences into rows of max_seq_len tokens.
    For each row, concatenate sequences (with optional separator tokens)
    until no more fit. Pad the remainder with pad_token_id.

    Greedy algorithm:
        1. Start with an empty row
        2. For each sequence (in order), if it fits in the current row
           (accounting for separator), add it; otherwise start a new row
        3. Pad each row to max_seq_len

    Also produce a sequence_ids tensor that maps each position to which
    sub-sequence it belongs (0, 1, 2, ... within each row). Padding gets -1.

    Args:
        sequences: List of token ID lists, each a variable-length sequence.
        max_seq_len: Maximum packed row length.
        pad_token_id: Token ID for padding.
        separator_token_id: If not None, insert this token between sequences
                           in a packed row.

    Returns:
        Tuple of:
            - packed_ids: LongTensor of shape (num_rows, max_seq_len)
            - sequence_ids: LongTensor of shape (num_rows, max_seq_len)
              where each position has the sub-sequence index (0-based within
              each row) or -1 for padding.
    """
    raise NotImplementedError()


def create_packing_attention_mask(sequence_ids: torch.Tensor) -> torch.Tensor:
    """Create a block-diagonal attention mask for packed sequences.

    Tokens should only attend to other tokens from the SAME sub-sequence.
    This creates a block-diagonal pattern in the attention matrix.

    For each row, position i can attend to position j if and only if:
        sequence_ids[row, i] == sequence_ids[row, j] AND
        sequence_ids[row, i] != -1 (not padding)

    Args:
        sequence_ids: Tensor of shape (batch, seq_len) with sub-sequence
                     indices (0, 1, 2, ...) and -1 for padding.

    Returns:
        Boolean attention mask of shape (batch, seq_len, seq_len).
        True = allowed to attend, False = masked out.
    """
    raise NotImplementedError()


def create_packing_position_ids(sequence_ids: torch.Tensor) -> torch.Tensor:
    """Create position IDs that reset for each sub-sequence.

    Each sub-sequence should have its own position IDs starting from 0.
    Padding positions get position 0 (doesn't matter, they're masked).

    Example:
        sequence_ids = [0, 0, 0, 1, 1, -1, -1]
        position_ids = [0, 1, 2, 0, 1,  0,  0]

    Args:
        sequence_ids: Tensor of shape (batch, seq_len).

    Returns:
        Position IDs tensor of shape (batch, seq_len), dtype long.
    """
    raise NotImplementedError()


def compute_packing_efficiency(
    sequences: list[list[int]],
    max_seq_len: int,
    num_packed_rows: int,
) -> dict:
    """Compute efficiency metrics for a packing configuration.

    Args:
        sequences: Original variable-length sequences.
        max_seq_len: Row length after packing.
        num_packed_rows: Number of packed rows produced.

    Returns:
        Dict with keys:
            "total_tokens": int — total non-padding tokens across all sequences
            "total_slots": int — num_packed_rows * max_seq_len
            "padding_tokens": int — total_slots - total_tokens
            "packing_efficiency": float — total_tokens / total_slots (0 to 1)
            "naive_rows": int — number of rows without packing (one seq per row)
            "speedup": float — naive_rows / num_packed_rows
    """
    raise NotImplementedError()
