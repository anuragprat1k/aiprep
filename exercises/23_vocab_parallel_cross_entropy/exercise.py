"""
Exercise 23: Vocab Parallel Cross Entropy
==========================================

Implement distributed cross-entropy loss that keeps logits sharded across GPUs,
avoiding the memory cost of all-gathering the full logit tensor.

WHY Vocab Parallel Cross Entropy matters:
    In tensor-parallel LLM training, the LM head is column-parallel-sharded
    so each GPU only computes logits for vocab_size/N columns. The naive
    approach all-gathers the full logits (batch*seq, vocab_size) on every
    GPU before computing cross-entropy — wasting massive memory.

    Vocab parallel cross entropy keeps logits distributed, coordinating via
    small all-reduce ops on scalars (max, sum, target logit) instead of
    gathering the full tensor. This is used in Megatron-LM, DeepSpeed,
    and most production frameworks.

    The key insight: cross-entropy = log_sum_exp(logits) - target_logit
    Both components can be computed in a distributed manner:
    - log_sum_exp: local max -> all-reduce max -> local shifted exp sum -> all-reduce sum
    - target_logit: each shard checks if its range contains the target, extracts if so

Dependencies: torch
"""

import torch


def naive_cross_entropy_parallel(
    logit_shards: list[torch.Tensor],
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Baseline: all-gather logits across shards, then compute cross-entropy.

    This is the naive approach that vocab parallel cross entropy improves upon.
    It gathers all shards into a full logit tensor, then uses standard CE.

    Args:
        logit_shards: List of N tensors, each shape (batch_seq, vocab_size // N).
            Represents logits sharded across N GPUs along the vocab dimension.
        labels: Target token ids, shape (batch_seq,). Values in [0, vocab_size)
            or ignore_index.
        ignore_index: Token id to ignore in loss computation. Default: -100.

    Returns:
        Scalar loss tensor (mean over valid tokens).
    """
    logits = torch.cat(logit_shards, dim=-1)  # (batch_seq, vocab_size)
    loss = torch.nn.functional.cross_entropy(
        logits, labels, ignore_index=ignore_index, reduction="mean"
    )
    return loss


def vocab_parallel_log_sum_exp(
    logit_shards: list[torch.Tensor],
) -> torch.Tensor:
    """Compute log-sum-exp across distributed logit shards without gathering.

    Algorithm:
        1. Compute local max per shard along vocab dim -> each shape (batch_seq,)
        2. All-reduce max across shards (element-wise maximum)
        3. Compute local shifted exp sum: sum(exp(logits_i - global_max)) per shard
        4. All-reduce sum of exp sums across shards
        5. Result: global_max + log(global_exp_sum)

    This is numerically stable because we subtract the global max before exp.

    Args:
        logit_shards: List of N tensors, each shape (batch_seq, vocab_size // N).

    Returns:
        log-sum-exp values, shape (batch_seq,).
    """
    # logit_shards # B, vocab // N
    local_max = torch.stack([logit_shard.max(dim=-1).values for logit_shard in logit_shards], dim=0) # N, B
    global_max = local_max.max(dim=0).values # B
    local_exp_sum = torch.stack([torch.exp(logit_shard - global_max.unsqueeze(-1)).sum(dim=-1) for logit_shard in logit_shards], dim=0) # N, B
    global_exp_sum = local_exp_sum.sum(dim=0) # B
    return global_max + torch.log(global_exp_sum) # B


def vocab_parallel_target_logits(
    logit_shards: list[torch.Tensor],
    labels: torch.Tensor,
    vocab_start_indices: list[int],
) -> torch.Tensor:
    """Extract target logits from the correct shard without gathering.

    Each shard covers a range [start, start + shard_vocab_size). For each token,
    exactly one shard contains the target logit. We extract from the correct
    shard and all-reduce sum (other shards contribute 0).

    Args:
        logit_shards: List of N tensors, each shape (batch_seq, shard_vocab_size).
        labels: Target token ids, shape (batch_seq,). Values in [0, vocab_size).
        vocab_start_indices: List of N ints, the starting vocab index for each shard.
            E.g., for 2 shards with vocab_size=1000: [0, 500].

    Returns:
        Target logit values, shape (batch_seq,).
    """
    shard_vocab_size = logit_shards[0].shape[1]
    target_logits = torch.zeros_like(labels) # (B,)
    vocab_start_tensor = torch.tensor(vocab_start_indices, device=labels.device) # (N,)

    stacked = torch.stack(logit_shards, dim=0) # N,B,v'
    local_labels = labels.unsqueeze(0) - vocab_start_tensor.unsqueeze(-1) # (1,B) - (N,1) -> (N,B)
    local_labels = local_labels.clamp(min=0, max=shard_vocab_size-1) # (N,B)

    gathered = stacked.gather(-1, local_labels.unsqueeze(-1)).squeeze(-1) #N, B
    vocab_ends = vocab_start_tensor + shard_vocab_size
    in_shard = (labels.unsqueeze(0) >= vocab_start_tensor.unsqueeze(-1)) & (labels.unsqueeze(0) < vocab_ends.unsqueeze(-1))
    return (gathered * in_shard).sum(dim=0)

def vocab_parallel_cross_entropy(
    logit_shards: list[torch.Tensor],
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute cross-entropy loss with vocab-parallel logits (no all-gather).

    Composes vocab_parallel_log_sum_exp and vocab_parallel_target_logits:
        loss_per_token = lse - target_logit
    Then masks out ignore_index tokens and returns mean over valid tokens.

    Args:
        logit_shards: List of N tensors, each shape (batch_seq, vocab_size // N).
        labels: Target token ids, shape (batch_seq,). Values in [0, vocab_size)
            or ignore_index.
        ignore_index: Token id to ignore in loss computation. Default: -100.

    Returns:
        Scalar loss tensor (mean over valid tokens).
    """
    vocab_log_sum_exp = vocab_parallel_log_sum_exp(logit_shards) # (B,)
    vocab_start_indices = [i * logit_shards[0].shape[1] for i in range(len(logit_shards))]
    vocab_target_logits = vocab_parallel_target_logits(logit_shards, labels, vocab_start_indices) # (B,)
    loss_per_token = vocab_log_sum_exp - vocab_target_logits # (B,)
    valid_mask = labels != ignore_index
    return loss_per_token[valid_mask].mean() if valid_mask.any() else torch.tensor(0.0, device=labels.device)


def estimate_memory_savings(
    batch_seq_len: int,
    vocab_size: int,
    num_gpus: int,
    dtype_bytes: int = 4,
) -> dict:
    """Estimate memory savings of vocab parallel CE vs naive all-gather approach.

    Naive approach: each GPU all-gathers full logits -> batch_seq_len * vocab_size * dtype_bytes per GPU
    Parallel approach: each GPU keeps its shard -> batch_seq_len * (vocab_size // num_gpus) * dtype_bytes per GPU

    Args:
        batch_seq_len: Total number of tokens (batch_size * seq_len).
        vocab_size: Full vocabulary size.
        num_gpus: Number of GPUs (tensor parallel degree).
        dtype_bytes: Bytes per element (4 for float32, 2 for float16/bfloat16).

    Returns:
        Dict with keys:
            - "naive_bytes_per_gpu": Memory for full logits on each GPU
            - "parallel_bytes_per_gpu": Memory for sharded logits on each GPU
            - "savings_ratio": naive / parallel (should equal num_gpus)
            - "naive_total_bytes": Total memory across all GPUs (naive)
            - "parallel_total_bytes": Total memory across all GPUs (parallel)
    """
    naive_bytes_per_gpu = batch_seq_len * vocab_size * dtype_bytes
    parallel_bytes_per_gpu = batch_seq_len * (vocab_size // num_gpus) * dtype_bytes
    savings_ratio = naive_bytes_per_gpu / parallel_bytes_per_gpu if parallel_bytes_per_gpu > 0 else float('inf')
    naive_total_bytes = naive_bytes_per_gpu * num_gpus
    parallel_total_bytes = parallel_bytes_per_gpu * num_gpus
    return {
        "naive_bytes_per_gpu": naive_bytes_per_gpu,
        "parallel_bytes_per_gpu": parallel_bytes_per_gpu,
        "savings_ratio": savings_ratio,
        "naive_total_bytes": naive_total_bytes,
        "parallel_total_bytes": parallel_total_bytes,
    }
