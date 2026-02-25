"""
Solution 13: Memory Estimation
"""


def count_parameters(
    vocab_size: int,
    d_model: int,
    num_layers: int,
    d_ff: int,
    num_heads: int,
    tie_embeddings: bool = False,
) -> dict:
    # Token embedding
    embedding = vocab_size * d_model

    # Per-layer attention: Q, K, V, O projections (weight + bias each)
    attention_per_layer = 4 * (d_model * d_model + d_model)

    # Per-layer FFN: up (d_model -> d_ff) + down (d_ff -> d_model), each with bias
    ffn_per_layer = (d_model * d_ff + d_ff) + (d_ff * d_model + d_model)

    # Per-layer LayerNorm: 2 LNs, each has weight + bias of size d_model
    layernorm_per_layer = 2 * (2 * d_model)

    # Final LayerNorm
    final_layernorm = 2 * d_model

    # Output head (LM head)
    output_head = 0 if tie_embeddings else vocab_size * d_model

    total = (
        embedding
        + num_layers * (attention_per_layer + ffn_per_layer + layernorm_per_layer)
        + final_layernorm
        + output_head
    )

    return {
        "embedding": embedding,
        "attention_per_layer": attention_per_layer,
        "ffn_per_layer": ffn_per_layer,
        "layernorm_per_layer": layernorm_per_layer,
        "final_layernorm": final_layernorm,
        "output_head": output_head,
        "total": total,
    }


def estimate_training_memory_bytes(
    total_params: int,
    bytes_per_param: int = 4,
    optimizer: str = "adam",
    mixed_precision: bool = False,
) -> dict:
    params_bytes = total_params * bytes_per_param
    gradients_bytes = total_params * bytes_per_param

    if optimizer == "adam":
        # Momentum + variance, always fp32
        optimizer_bytes = 2 * total_params * 4
    else:  # sgd
        optimizer_bytes = 0

    # Master weights: needed when model is in fp16 and we need fp32 copy
    if mixed_precision and bytes_per_param < 4:
        master_weights_bytes = total_params * 4
    else:
        master_weights_bytes = 0

    total_bytes = params_bytes + gradients_bytes + optimizer_bytes + master_weights_bytes
    total_gb = total_bytes / (1024 ** 3)

    return {
        "params_bytes": params_bytes,
        "gradients_bytes": gradients_bytes,
        "optimizer_bytes": optimizer_bytes,
        "master_weights_bytes": master_weights_bytes,
        "total_bytes": total_bytes,
        "total_gb": total_gb,
    }


def estimate_activation_memory_bytes(
    batch_size: int,
    seq_len: int,
    d_model: int,
    num_layers: int,
    d_ff: int,
    num_heads: int,
    bytes_per_element: int = 2,
) -> dict:
    # Per-layer activations (element counts):
    attn_input = batch_size * seq_len * d_model
    qkv = 3 * batch_size * seq_len * d_model
    attn_scores = batch_size * num_heads * seq_len * seq_len
    attn_output = batch_size * seq_len * d_model
    ffn_input = batch_size * seq_len * d_model
    ffn_intermediate = batch_size * seq_len * d_ff
    ffn_output = batch_size * seq_len * d_model

    elements_per_layer = (
        attn_input + qkv + attn_scores + attn_output
        + ffn_input + ffn_intermediate + ffn_output
    )

    per_layer_bytes = elements_per_layer * bytes_per_element
    total_bytes = per_layer_bytes * num_layers
    total_gb = total_bytes / (1024 ** 3)

    return {
        "per_layer_bytes": per_layer_bytes,
        "total_bytes": total_bytes,
        "total_gb": total_gb,
    }


def will_it_fit(
    vocab_size: int,
    d_model: int,
    num_layers: int,
    d_ff: int,
    num_heads: int,
    batch_size: int,
    seq_len: int,
    gpu_memory_gb: float,
    tie_embeddings: bool = False,
    optimizer: str = "adam",
    mixed_precision: bool = True,
) -> dict:
    params = count_parameters(vocab_size, d_model, num_layers, d_ff, num_heads, tie_embeddings)
    total_params = params["total"]

    bytes_per_param = 2 if mixed_precision else 4
    training_mem = estimate_training_memory_bytes(
        total_params, bytes_per_param, optimizer, mixed_precision
    )

    bytes_per_element = 2 if mixed_precision else 4
    activation_mem = estimate_activation_memory_bytes(
        batch_size, seq_len, d_model, num_layers, d_ff, num_heads, bytes_per_element
    )

    param_memory_gb = training_mem["total_gb"]
    activation_memory_gb = activation_mem["total_gb"]
    total_memory_gb = param_memory_gb + activation_memory_gb

    return {
        "total_params": total_params,
        "param_memory_gb": param_memory_gb,
        "activation_memory_gb": activation_memory_gb,
        "total_memory_gb": total_memory_gb,
        "gpu_memory_gb": gpu_memory_gb,
        "fits": total_memory_gb <= gpu_memory_gb,
        "utilization": total_memory_gb / gpu_memory_gb,
    }
