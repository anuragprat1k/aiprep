"""
Solution 32: Atomic Torch Op Flash Cards
"""

import torch
import torch.nn.functional as F


# --- RESHAPE FAMILY -------------------------------------------------------

def add_dim(x, dim):
    return x.unsqueeze(dim)


def drop_singleton_dim(x, dim):
    return x.squeeze(dim)


def merge_last_two_dims(x):
    return x.flatten(-2)


def split_last_dim(x, num_heads):
    *lead, d = x.shape
    return x.view(*lead, num_heads, d // num_heads)


def reshape_for_attention(x, num_heads):
    B, S, D = x.shape
    return x.view(B, S, num_heads, D // num_heads).transpose(1, 2)


def reshape_from_attention(x):
    B, H, S, Dh = x.shape
    return x.transpose(1, 2).contiguous().view(B, S, H * Dh)


# --- BROADCASTING TRICKS --------------------------------------------------

def outer_product(a, b):
    return a.unsqueeze(1) * b.unsqueeze(0)


def pairwise_equal(a, b):
    return a.unsqueeze(1) == b.unsqueeze(0)


# --- REPEAT vs REPEAT_INTERLEAVE -----------------------------------------

def repeat_kv_heads(kv, n_rep):
    return kv.repeat_interleave(n_rep, dim=1)


def tile_along_batch(x, n):
    repeats = [n] + [1] * (x.dim() - 1)
    return x.repeat(*repeats)


def expand_mask_to_batch(mask, batch_size):
    return mask.unsqueeze(0).expand(batch_size, *mask.shape)


# --- MASKING --------------------------------------------------------------

def causal_mask(seq_len):
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))


def apply_causal_mask(scores):
    S = scores.size(-1)
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=scores.device), diagonal=1)
    return scores.masked_fill(mask, float("-inf"))


# --- GATHER / SCATTER / INDEX --------------------------------------------

def gather_target_logits(logits, targets):
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def scatter_add_at_indices(size, indices, values):
    out = torch.zeros(size, dtype=values.dtype, device=values.device)
    return out.scatter_add_(0, indices, values)


def one_hot(indices, num_classes):
    return F.one_hot(indices, num_classes=num_classes).float()


def nonzero_positions(mask):
    return mask.nonzero(as_tuple=True)[0]


# --- TOP-K / SORTING / CUMSUM --------------------------------------------

def top_k_indices(x, k):
    return torch.topk(x, k, dim=-1).indices


def top_p_mask(probs, p):
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)
    # keep the token that crosses p (standard convention): shift cumprobs right
    keep_sorted = (cumprobs - sorted_probs) < p
    keep = torch.zeros_like(probs, dtype=torch.bool)
    keep.scatter_(-1, sorted_idx, keep_sorted)
    return keep


# --- ARANGE / OUTER / RoPE-LIKE ------------------------------------------

def position_ids(seq_len):
    return torch.arange(seq_len, dtype=torch.long)


def rope_angles(seq_len, d_head, base=10000.0):
    positions = torch.arange(seq_len, dtype=torch.float)
    inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2, dtype=torch.float) / d_head))
    return positions.unsqueeze(1) * inv_freq.unsqueeze(0)


# --- DTYPE CASTING --------------------------------------------------------

def bool_to_float_mask(mask):
    return torch.zeros_like(mask, dtype=torch.float).masked_fill(~mask, float("-inf"))


# --- NUMERICAL STABILITY -------------------------------------------------

def stable_logsumexp(x, dim):
    m = x.max(dim=dim, keepdim=True).values
    return (m + (x - m).exp().sum(dim=dim, keepdim=True).log()).squeeze(dim)


def safe_log(x, eps=1e-9):
    return x.clamp_min(eps).log()


# --- CAT vs STACK ---------------------------------------------------------

def stack_along_new_dim(tensors, dim):
    return torch.stack(tensors, dim=dim)


def concat_along_existing_dim(tensors, dim):
    return torch.cat(tensors, dim=dim)
