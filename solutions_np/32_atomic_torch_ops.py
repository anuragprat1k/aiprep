"""
Solution 32 (NumPy): Atomic NumPy Op Flash Cards
"""

import numpy as np


# --- RESHAPE FAMILY -------------------------------------------------------

def add_dim(x, dim):
    return np.expand_dims(x, dim)


def drop_singleton_dim(x, dim):
    return np.squeeze(x, axis=dim)


def merge_last_two_dims(x):
    return x.reshape(*x.shape[:-2], -1)


def split_last_dim(x, num_heads):
    *lead, d = x.shape
    return x.reshape(*lead, num_heads, d // num_heads)


def reshape_for_attention(x, num_heads):
    B, S, D = x.shape
    return x.reshape(B, S, num_heads, D // num_heads).transpose(0, 2, 1, 3)


def reshape_from_attention(x):
    B, H, S, Dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, S, H * Dh)


# --- BROADCASTING TRICKS --------------------------------------------------

def outer_product(a, b):
    return a[:, None] * b[None, :]


def pairwise_equal(a, b):
    return a[:, None] == b[None, :]


# --- REPEAT vs TILE -------------------------------------------------------

def repeat_kv_heads(kv, n_rep):
    return np.repeat(kv, n_rep, axis=1)


def tile_along_batch(x, n):
    reps = (n,) + (1,) * (x.ndim - 1)
    return np.tile(x, reps)


def expand_mask_to_batch(mask, batch_size):
    return np.broadcast_to(mask, (batch_size,) + mask.shape)


# --- MASKING --------------------------------------------------------------

def causal_mask(seq_len):
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def apply_causal_mask(scores):
    S = scores.shape[-1]
    upper = np.triu(np.ones((S, S), dtype=bool), k=1)
    return np.where(upper, -np.inf, scores)


# --- GATHER / SCATTER / INDEX --------------------------------------------

def gather_target_logits(logits, targets):
    return logits[np.arange(logits.shape[0]), targets]


def scatter_add_at_indices(size, indices, values):
    out = np.zeros(size, dtype=values.dtype)
    np.add.at(out, indices, values)
    return out


def one_hot(indices, num_classes):
    return np.eye(num_classes, dtype=np.float32)[indices]


def nonzero_positions(mask):
    return np.flatnonzero(mask)


# --- TOP-K / SORTING / CUMSUM --------------------------------------------

def top_k_indices(x, k):
    # argpartition gives unordered top-k; then sort that slice descending.
    part = np.argpartition(x, -k, axis=-1)[..., -k:]
    # Sort the partition descending by value
    part_vals = np.take_along_axis(x, part, axis=-1)
    order = np.argsort(-part_vals, axis=-1)
    return np.take_along_axis(part, order, axis=-1)


def top_p_mask(probs, p):
    order = np.argsort(-probs, axis=-1)  # descending
    sorted_probs = np.take_along_axis(probs, order, axis=-1)
    cumprobs = np.cumsum(sorted_probs, axis=-1)
    keep_sorted = (cumprobs - sorted_probs) < p
    # Scatter keep_sorted back to original ordering using the inverse permutation
    inv_order = np.argsort(order, axis=-1)
    return np.take_along_axis(keep_sorted, inv_order, axis=-1)


# --- ARANGE / OUTER / RoPE-LIKE ------------------------------------------

def position_ids(seq_len):
    return np.arange(seq_len, dtype=np.int64)


def rope_angles(seq_len, d_head, base=10000.0):
    positions = np.arange(seq_len, dtype=np.float32)
    inv_freq = 1.0 / (base ** (np.arange(0, d_head, 2, dtype=np.float32) / d_head))
    return positions[:, None] * inv_freq[None, :]


# --- DTYPE CASTING --------------------------------------------------------

def bool_to_float_mask(mask):
    return np.where(mask, 0.0, -np.inf)


# --- NUMERICAL STABILITY -------------------------------------------------

def stable_logsumexp(x, dim):
    m = np.max(x, axis=dim, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=dim, keepdims=True))
    return np.squeeze(out, axis=dim)


def safe_log(x, eps=1e-9):
    return np.log(np.maximum(x, eps))


# --- CAT vs STACK ---------------------------------------------------------

def stack_along_new_dim(arrays, dim):
    return np.stack(arrays, axis=dim)


def concat_along_existing_dim(arrays, dim):
    return np.concatenate(arrays, axis=dim)
