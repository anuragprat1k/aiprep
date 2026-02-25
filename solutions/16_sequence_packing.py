"""
Solution 16: Sequence Packing
"""

import torch
from typing import Optional


def pack_sequences(sequences, max_seq_len, pad_token_id=0, separator_token_id=None):
    rows = []       # list of token-id lists (each will be padded to max_seq_len)
    seq_id_rows = []  # parallel list of sequence-id lists

    current_row = []
    current_seq_ids = []
    current_seq_idx = 0

    for seq in sequences:
        sep_len = 1 if separator_token_id is not None and len(current_row) > 0 else 0
        needed = len(seq) + sep_len

        if len(current_row) + needed > max_seq_len:
            # Pad and finalize current row
            pad_len = max_seq_len - len(current_row)
            current_row.extend([pad_token_id] * pad_len)
            current_seq_ids.extend([-1] * pad_len)
            rows.append(current_row)
            seq_id_rows.append(current_seq_ids)
            # Start new row
            current_row = []
            current_seq_ids = []
            current_seq_idx = 0
            sep_len = 0  # no separator at start of new row

        # Add separator if needed
        if sep_len > 0:
            current_row.append(separator_token_id)
            current_seq_ids.append(current_seq_idx)
            current_seq_idx += 1

        # Wait, the separator should belong to neither sequence or to the previous one.
        # Actually, let me re-think: the separator is an extra token between sequences.
        # For sequence_ids, the separator shouldn't belong to any sequence. But for simplicity,
        # let's treat it as part of the next sequence. Actually, let me just NOT assign it to
        # a sequence - but that complicates things. Let me restart the logic.

    # Restart with cleaner logic
    rows = []
    seq_id_rows = []
    current_tokens = []
    current_seq_ids = []
    current_seq_idx = 0

    for seq in sequences:
        sep_len = 1 if (separator_token_id is not None and len(current_tokens) > 0) else 0
        needed = len(seq) + sep_len

        if needed > max_seq_len:
            # Sequence itself is too long, truncate it
            seq = seq[:max_seq_len]
            needed = len(seq)
            sep_len = 0

        if len(current_tokens) + needed > max_seq_len:
            # Finalize current row
            pad_len = max_seq_len - len(current_tokens)
            current_tokens.extend([pad_token_id] * pad_len)
            current_seq_ids.extend([-1] * pad_len)
            rows.append(current_tokens)
            seq_id_rows.append(current_seq_ids)
            current_tokens = []
            current_seq_ids = []
            current_seq_idx = 0
            sep_len = 0

        if sep_len > 0:
            current_tokens.append(separator_token_id)
            # Separator gets its own -1 or we can assign to prev/next.
            # Most implementations treat separator as not belonging to any sequence.
            current_seq_ids.append(-1)

        current_tokens.extend(seq)
        current_seq_ids.extend([current_seq_idx] * len(seq))
        current_seq_idx += 1

    # Finalize last row
    if current_tokens:
        pad_len = max_seq_len - len(current_tokens)
        current_tokens.extend([pad_token_id] * pad_len)
        current_seq_ids.extend([-1] * pad_len)
        rows.append(current_tokens)
        seq_id_rows.append(current_seq_ids)

    packed_ids = torch.tensor(rows, dtype=torch.long)
    sequence_ids = torch.tensor(seq_id_rows, dtype=torch.long)
    return packed_ids, sequence_ids


def create_packing_attention_mask(sequence_ids):
    # sequence_ids: (batch, seq_len)
    # For each row, mask[i, j] = True iff seq_ids[i] == seq_ids[j] and seq_ids[i] != -1
    # Expand for broadcasting: (batch, seq_len, 1) vs (batch, 1, seq_len)
    ids_row = sequence_ids.unsqueeze(2)  # (batch, seq_len, 1)
    ids_col = sequence_ids.unsqueeze(1)  # (batch, 1, seq_len)
    mask = (ids_row == ids_col) & (ids_row != -1)
    return mask


def create_packing_position_ids(sequence_ids):
    batch, seq_len = sequence_ids.shape
    position_ids = torch.zeros_like(sequence_ids)
    for b in range(batch):
        counters = {}
        for i in range(seq_len):
            sid = sequence_ids[b, i].item()
            if sid == -1:
                position_ids[b, i] = 0
            else:
                if sid not in counters:
                    counters[sid] = 0
                position_ids[b, i] = counters[sid]
                counters[sid] += 1
    return position_ids


def compute_packing_efficiency(sequences, max_seq_len, num_packed_rows):
    total_tokens = sum(len(s) for s in sequences)
    total_slots = num_packed_rows * max_seq_len
    padding_tokens = total_slots - total_tokens
    packing_efficiency = total_tokens / total_slots if total_slots > 0 else 0.0
    naive_rows = len(sequences)
    speedup = naive_rows / num_packed_rows if num_packed_rows > 0 else 0.0

    return {
        "total_tokens": total_tokens,
        "total_slots": total_slots,
        "padding_tokens": padding_tokens,
        "packing_efficiency": packing_efficiency,
        "naive_rows": naive_rows,
        "speedup": speedup,
    }
