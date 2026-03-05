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
    rows_packed, current_row = [], []
    row_seq_ids, current_seq_ids = [], []
    for seq_id, seq in enumerate(sequences):
        # can add each seq in one go, just need to decide if it goes on this row or next
        sep_len = 1 if separator_token_id is not None and len(current_row) > 0 else 0
        this_row = len(current_row) + sep_len + len(seq) <= max_seq_len
        if not this_row:
            # finish last row
            pad_len = max_seq_len - len(current_row) - sep_len
            if separator_token_id is not None:
                current_row.append(separator_token_id)
                current_seq_ids.append(-1)
            rows_packed.append(current_row + [pad_token_id] * pad_len)
            row_seq_ids.append(current_seq_ids + [-1] * pad_len)
            current_row, current_seq_ids = [], []
        
        current_row.extend(seq)
        current_seq_ids.extend([seq_id] * len(seq))
    
    # final padding
    if len(current_row) > 0:
        sep_len = 1 if separator_token_id is not None and len(current_row) > 0 else 0
        pad_len = max_seq_len - len(current_row) - sep_len
        if separator_token_id is not None:
                current_row.append(separator_token_id)
                current_seq_ids.append(-1)
        rows_packed.append(current_row + [pad_token_id] * pad_len)
        row_seq_ids.append(current_seq_ids + [-1] * pad_len)

    return torch.tensor(rows_packed), torch.tensor(row_seq_ids)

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
    ids_row = sequence_ids.unsqueeze(1) # B, 1, seq_len
    ids_col = sequence_ids.unsqueeze(2) # B, seq_len, 1
    return (ids_row == ids_col) & (ids_row != -1)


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
    position_ids = torch.zeros_like(sequence_ids)
    B, S = sequence_ids.shape
    for b in range(B):
        counter = {}
        for s in range(S):
            tok = sequence_ids[b,s].item()
            if tok == -1:
                break
            if tok not in counter:
                counter[tok] = 0
            position_ids[b,s] = counter[tok]
            counter[tok] += 1
    return position_ids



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
    total_tokens = sum(len(s) for s in sequences)
    total_slots = num_packed_rows * max_seq_len
    padding_tokens = total_slots - total_tokens
    packing_efficiency = total_tokens / total_slots
    naive_rows = len(sequences)
    speedup = naive_rows / num_packed_rows
    return {
        "total_tokens": total_tokens,
        "total_slots": total_slots,
        "padding_tokens": padding_tokens,
        "packing_efficiency": packing_efficiency,
        "naive_rows": naive_rows,
        "speedup": speedup
    }
