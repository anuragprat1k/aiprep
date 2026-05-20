"""
Exercise 32 (NumPy): Atomic NumPy Op Flash Cards
=================================================

Pure-NumPy port of the torch flash-card deck. Same 26 one-liner drills, but
in NumPy idioms — useful when the interviewer says "no torch" or when you're
writing reference / debugging code outside an autograd graph.

torch -> numpy cheat sheet:
    x.unsqueeze(d)            ->  np.expand_dims(x, d)   or  x[..., None] / x[:, None, ...]
    x.squeeze(d)              ->  np.squeeze(x, axis=d)
    x.view / x.reshape        ->  x.reshape
    x.flatten(-2)             ->  x.reshape(*x.shape[:-2], -1)
    x.transpose(1, 2)         ->  x.transpose(0, 2, 1, ...)   or  np.swapaxes
    x.contiguous()            ->  np.ascontiguousarray (rarely needed; reshape copies)
    x.expand(...)             ->  np.broadcast_to(x, shape)
    x.repeat(...)             ->  np.tile(x, reps)
    x.repeat_interleave(n,d)  ->  np.repeat(x, n, axis=d)
    torch.tril / triu         ->  np.tril / np.triu
    x.masked_fill(mask, val)  ->  np.where(mask, val, x)
    x.gather(dim, idx)        ->  np.take_along_axis(x, idx, axis=dim)
    out.scatter_add_(0,i,v)   ->  np.add.at(out, i, v)
    F.one_hot(idx, n)         ->  np.eye(n)[idx]            (float by default)
    mask.nonzero(as_tuple=T)  ->  np.flatnonzero(mask)
    torch.topk(x, k).indices  ->  np.argpartition(x, -k)[..., -k:]  (unordered)
                                  or argsort + slice for sorted top-k
    torch.cumsum / sort       ->  np.cumsum / np.sort  (np.argsort for indices)
    x.clamp_min(eps)          ->  np.maximum(x, eps)
    torch.logsumexp(x, dim)   ->  hand-roll with np.max + np.log + np.exp
    torch.cat                 ->  np.concatenate
    torch.stack               ->  np.stack

Dependencies: numpy
"""

import numpy as np


# ---------------------------------------------------------------------------
# RESHAPE FAMILY
# ---------------------------------------------------------------------------

def add_dim(x: np.ndarray, dim: int) -> np.ndarray:
    """Insert a singleton dim at position `dim`.

    Example: (B, S, D) at dim=1 -> (B, 1, S, D). The np equivalent of
    torch's unsqueeze. Used everywhere for aligning broadcast shapes.
    """
    raise NotImplementedError()


def drop_singleton_dim(x: np.ndarray, dim: int) -> np.ndarray:
    """Remove the singleton dim at position `dim`.

    Inverse of add_dim. np.squeeze with axis= specified (no axis arg would
    drop ALL singletons, which is rarely what you want).
    """
    raise NotImplementedError()


def merge_last_two_dims(x: np.ndarray) -> np.ndarray:
    """Collapse the last two dims into one.

    (B, H, S, D) -> (B, H, S * D). End of MHA when concatenating heads.
    """
    raise NotImplementedError()


def split_last_dim(x: np.ndarray, num_heads: int) -> np.ndarray:
    """Split the last dim into (num_heads, head_dim).

    (B, S, D) -> (B, S, num_heads, D // num_heads).
    """
    raise NotImplementedError()


def reshape_for_attention(x: np.ndarray, num_heads: int) -> np.ndarray:
    """The full MHA pre-attention reshape.

    (B, S, D) -> (B, num_heads, S, head_dim). reshape + transpose.
    """
    raise NotImplementedError()


def reshape_from_attention(x: np.ndarray) -> np.ndarray:
    """The full MHA post-attention reshape.

    (B, num_heads, S, head_dim) -> (B, S, D). transpose + reshape.
    np.reshape handles non-contiguous arrays automatically (copies if it
    has to), so you don't need an explicit ascontiguousarray in between
    like torch's .contiguous().
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# BROADCASTING TRICKS
# ---------------------------------------------------------------------------

def outer_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Outer product of two 1-D vectors via broadcasting.

    a: (N,), b: (M,) -> (N, M). Implement using expand_dims / None indexing,
    NOT np.outer (the point is the broadcasting pattern).
    """
    raise NotImplementedError()


def pairwise_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise equality matrix via broadcasting.

    a, b: (N,) -> (N, N) bool where out[i, j] = (a[i] == b[j]).
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# REPEAT vs TILE
# ---------------------------------------------------------------------------

def repeat_kv_heads(kv: np.ndarray, n_rep: int) -> np.ndarray:
    """Replicate each KV head n_rep times along the head dimension.

    (B, num_kv_heads, S, D) -> (B, num_kv_heads * n_rep, S, D), with the
    INTERLEAVED layout: [h0, h0, ..., h1, h1, ...]. Use np.repeat (not
    np.tile, which would give [h0, h1, h0, h1, ...]).
    """
    raise NotImplementedError()


def tile_along_batch(x: np.ndarray, n: int) -> np.ndarray:
    """Tile the whole tensor n times along the batch dimension.

    (B, ...) -> (B * n, ...) where the WHOLE block repeats:
        [row0, row1, ..., row_{B-1}, row0, row1, ...]
    Use np.tile. Contrast with repeat_kv_heads above.
    """
    raise NotImplementedError()


def expand_mask_to_batch(mask: np.ndarray, batch_size: int) -> np.ndarray:
    """Broadcast a (S, S) mask to (batch_size, S, S) WITHOUT copying memory.

    Use np.broadcast_to — like torch's .expand, it returns a view (stride=0
    on the broadcast dim), so it's free.
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# MASKING
# ---------------------------------------------------------------------------

def causal_mask(seq_len: int) -> np.ndarray:
    """Lower-triangular boolean causal mask of shape (seq_len, seq_len).

    out[i, j] = True iff j <= i.
    """
    raise NotImplementedError()


def apply_causal_mask(scores: np.ndarray) -> np.ndarray:
    """Apply a causal mask to attention scores of shape (..., S, S).

    Set strictly-upper-triangular entries to -inf. Use np.where with a
    boolean upper-triangular mask.
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# GATHER / SCATTER / INDEX
# ---------------------------------------------------------------------------

def gather_target_logits(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """For each row, pick out logits[row, targets[row]].

    logits: (B, V), targets: (B,) int -> (B,).
    Either fancy-index with np.arange(B), or use np.take_along_axis with
    targets[:, None] then squeeze. Both are idiomatic.
    """
    raise NotImplementedError()


def scatter_add_at_indices(
    size: int, indices: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Build a 1-D array of length `size`, accumulating `values` at `indices`.

    Repeated indices must ADD. np's gotcha: `out[indices] += values` does
    NOT accumulate for repeated indices (each location is read once and
    written once). Use np.add.at(out, indices, values) for true scatter-add.
    """
    raise NotImplementedError()


def one_hot(indices: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert an int index array into a float one-hot array.

    indices: (..., ) int -> (..., num_classes) float. The cleanest idiom is
    np.eye(num_classes)[indices], which broadcasts over leading dims.
    """
    raise NotImplementedError()


def nonzero_positions(mask: np.ndarray) -> np.ndarray:
    """Return indices where the boolean mask is True.

    mask: (N,) bool -> (K,) int. Use np.flatnonzero for the 1-D case
    (or np.nonzero(mask)[0] — both return a 1-D int array).
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# TOP-K / SORTING / CUMSUM
# ---------------------------------------------------------------------------

def top_k_indices(x: np.ndarray, k: int) -> np.ndarray:
    """Return the indices of the k largest values along the last axis.

    x: (..., V) -> (..., k). NumPy has no torch.topk; use np.argpartition
    on -x (or x with -k) to get the k largest *unordered*, then sort that
    slice descending for a stable ordering.
    """
    raise NotImplementedError()


def top_p_mask(probs: np.ndarray, p: float) -> np.ndarray:
    """Boolean mask of which tokens to KEEP under nucleus sampling.

    probs: (..., V) already softmaxed. The nucleus is the smallest set of
    tokens whose cumulative probability >= p, when scanning in descending
    order.

    Steps:
        1. Sort probs descending along the last axis (use np.argsort + slicing)
        2. cumsum
        3. KEEP where (cumsum - sorted_probs) < p   (token that crosses p is
           still kept — standard convention)
        4. Scatter the boolean back to the original ordering: this is the
           "inverse permutation" trick — np.take_along_axis the keep mask
           with argsort of argsort.

    Returns: (..., V) bool, True = keep.
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# ARANGE / OUTER / RoPE-LIKE
# ---------------------------------------------------------------------------

def position_ids(seq_len: int) -> np.ndarray:
    """A 1-D int64 array [0, 1, ..., seq_len - 1]."""
    raise NotImplementedError()


def rope_angles(seq_len: int, d_head: int, base: float = 10000.0) -> np.ndarray:
    """Precompute RoPE rotation angles.

    Returns (seq_len, d_head // 2) where angles[pos, i] = pos / base^(2i/d_head).
    Build via arange + outer broadcast.
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# DTYPE CASTING
# ---------------------------------------------------------------------------

def bool_to_float_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a bool mask (True=keep) to a 0 / -inf additive mask.

    True -> 0.0, False -> -inf. np.where(mask, 0.0, -np.inf) is the
    cleanest one-liner. Result dtype must be floating-point.
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# NUMERICAL STABILITY
# ---------------------------------------------------------------------------

def stable_logsumexp(x: np.ndarray, dim: int) -> np.ndarray:
    """Numerically stable log-sum-exp along `dim`, with the reduced dim removed.

    Do NOT call scipy.special.logsumexp — hand-roll it:
        lse(x) = m + log(sum(exp(x - m)))    where m = max(x, dim, keepdims=True)
    """
    raise NotImplementedError()


def safe_log(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """log(x) clamped away from zero, so log(0) doesn't return -inf.

    Use np.maximum(x, eps) before np.log.
    """
    raise NotImplementedError()


# ---------------------------------------------------------------------------
# CAT vs STACK
# ---------------------------------------------------------------------------

def stack_along_new_dim(arrays: list, dim: int) -> np.ndarray:
    """Combine same-shape arrays by INSERTING a new axis.

    Use np.stack — it creates a new axis at position `dim`. Contrast with
    concatenate, which extends an existing one.
    """
    raise NotImplementedError()


def concat_along_existing_dim(arrays: list, dim: int) -> np.ndarray:
    """Combine arrays by EXTENDING an existing axis.

    Use np.concatenate. The arrays must agree on every axis except `dim`.
    """
    raise NotImplementedError()
