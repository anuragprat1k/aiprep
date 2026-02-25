"""
Solution 17: Fused Operations
"""

import torch
import torch.nn.functional as F
from typing import Optional


def fused_masked_softmax(scores, mask=None, scale=None):
    if scale is not None:
        scores = scores * scale
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    return F.softmax(scores, dim=-1)


def fused_bias_gelu(x, bias):
    return F.gelu(x + bias)


def fused_residual_layernorm(residual, x, weight, bias, eps=1e-5):
    hidden = residual + x
    mean = hidden.mean(dim=-1, keepdim=True)
    var = hidden.var(dim=-1, unbiased=False, keepdim=True)
    normed = (hidden - mean) / torch.sqrt(var + eps)
    normed = normed * weight + bias
    return hidden, normed


def fused_linear_cross_entropy(hidden, weight, labels, ignore_index=-100):
    batch, seq_len, d_model = hidden.shape
    hidden_flat = hidden.reshape(-1, d_model)   # (N, d_model)
    labels_flat = labels.reshape(-1)             # (N,)

    chunk_size = 1024
    N = hidden_flat.shape[0]
    total_loss = torch.tensor(0.0, device=hidden.device, dtype=hidden.dtype)
    num_valid = 0

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        logits_chunk = hidden_flat[start:end] @ weight.T  # (chunk, vocab)
        labels_chunk = labels_flat[start:end]

        # Count valid tokens in this chunk
        valid_mask = labels_chunk != ignore_index
        n_valid = valid_mask.sum().item()

        if n_valid > 0:
            loss_chunk = F.cross_entropy(
                logits_chunk, labels_chunk,
                ignore_index=ignore_index, reduction='sum'
            )
            total_loss = total_loss + loss_chunk
            num_valid += n_valid

    if num_valid == 0:
        return torch.tensor(0.0, device=hidden.device, dtype=hidden.dtype)
    return total_loss / num_valid
