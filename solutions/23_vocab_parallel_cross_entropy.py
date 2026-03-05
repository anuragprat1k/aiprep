"""
Solution 23: Vocab Parallel Cross Entropy
"""

import torch
import torch.nn.functional as F


def naive_cross_entropy_parallel(logit_shards, labels, ignore_index=-100):
    # All-gather: concatenate shards along vocab dim
    full_logits = torch.cat(logit_shards, dim=-1)
    return F.cross_entropy(full_logits, labels, ignore_index=ignore_index)


def vocab_parallel_log_sum_exp(logit_shards):
    # 1. Local max per shard
    local_maxes = [shard.max(dim=-1).values for shard in logit_shards]

    # 2. All-reduce max (element-wise maximum across shards)
    global_max = local_maxes[0]
    for m in local_maxes[1:]:
        global_max = torch.maximum(global_max, m)

    # 3. Local shifted exp sum per shard
    local_exp_sums = []
    for shard in logit_shards:
        shifted = shard - global_max.unsqueeze(-1)
        local_exp_sums.append(shifted.exp().sum(dim=-1))

    # 4. All-reduce sum of exp sums
    global_exp_sum = sum(local_exp_sums)

    # 5. log-sum-exp = global_max + log(global_exp_sum)
    return global_max + torch.log(global_exp_sum)


def vocab_parallel_target_logits(logit_shards, labels, vocab_start_indices):
    shard_size = logit_shards[0].shape[-1]
    result = torch.zeros_like(labels, dtype=logit_shards[0].dtype)

    for shard, start in zip(logit_shards, vocab_start_indices):
        local_labels = labels - start
        in_range = (local_labels >= 0) & (local_labels < shard_size)
        # Clamp to valid range for gather (out-of-range will be zeroed out)
        clamped = local_labels.clamp(0, shard_size - 1)
        gathered = shard.gather(dim=-1, index=clamped.unsqueeze(-1)).squeeze(-1)
        result += gathered * in_range.float()

    return result


def vocab_parallel_cross_entropy(logit_shards, labels, ignore_index=-100):
    shard_size = logit_shards[0].shape[-1]
    vocab_start_indices = [i * shard_size for i in range(len(logit_shards))]

    lse = vocab_parallel_log_sum_exp(logit_shards)
    target_logit = vocab_parallel_target_logits(logit_shards, labels, vocab_start_indices)

    loss_per_token = lse - target_logit

    # Mask ignore_index
    valid = labels != ignore_index
    if valid.sum() == 0:
        return torch.tensor(0.0, dtype=logit_shards[0].dtype)

    return loss_per_token[valid].mean()


def estimate_memory_savings(batch_seq_len, vocab_size, num_gpus, dtype_bytes=4):
    naive_per_gpu = batch_seq_len * vocab_size * dtype_bytes
    parallel_per_gpu = batch_seq_len * (vocab_size // num_gpus) * dtype_bytes
    return {
        "naive_bytes_per_gpu": naive_per_gpu,
        "parallel_bytes_per_gpu": parallel_per_gpu,
        "savings_ratio": naive_per_gpu / parallel_per_gpu,
        "naive_total_bytes": naive_per_gpu * num_gpus,
        "parallel_total_bytes": parallel_per_gpu * num_gpus,
    }
