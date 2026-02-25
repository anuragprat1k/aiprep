"""
Exercise 13: Memory Estimation
==============================

Estimate the GPU memory required to train a transformer model.

WHY Memory Estimation matters:
    Before launching a training run, you need to know whether your model will
    fit on your hardware. GPU OOM (out-of-memory) errors are the most common
    failure mode in LLM training. Understanding memory breakdown — parameters,
    gradients, optimizer states, and activations — lets you choose the right
    combination of batch size, model size, precision, and parallelism strategy.

    A back-of-the-envelope calculation can save hours of failed experiments.

Key formulas:
    - Parameters: embeddings + num_layers * (attention + FFN + layernorms) + final LN
    - Attention params per layer: 4 * d_model^2 (Q, K, V, O projections)
    - FFN params per layer: 2 * d_model * d_ff (up + down projections)
    - LayerNorm params per layer: 2 * 2 * d_model (weight + bias for 2 LNs)
    - Training memory ≈ params + gradients + optimizer_states + activations
    - Adam states: 2 copies of params (momentum + variance)
    - Mixed precision: master weights in fp32, model in fp16/bf16

Dependencies: None (pure math)
"""


def count_parameters(
    vocab_size: int,
    d_model: int,
    num_layers: int,
    d_ff: int,
    num_heads: int,
    tie_embeddings: bool = False,
) -> dict:
    """Count parameters in a standard transformer decoder.

    Architecture (per layer):
        - Self-attention: W_q, W_k, W_v, W_o each (d_model, d_model) + biases
        - FFN: W_up (d_model, d_ff), W_down (d_ff, d_model) + biases
        - 2x LayerNorm: weight + bias, each of size d_model

    Additional:
        - Token embedding: (vocab_size, d_model)
        - Final LayerNorm: weight + bias of size d_model
        - Output head (LM head): (d_model, vocab_size) — unless tied with embedding

    Args:
        vocab_size: Vocabulary size.
        d_model: Model/hidden dimension.
        num_layers: Number of transformer layers.
        d_ff: Feed-forward intermediate dimension.
        num_heads: Number of attention heads (not used in counting, but
                   included for API consistency).
        tie_embeddings: If True, output head shares weights with embedding.

    Returns:
        Dict with keys:
            "embedding": int — token embedding params
            "attention_per_layer": int — attention params per layer (weights + biases)
            "ffn_per_layer": int — FFN params per layer (weights + biases)
            "layernorm_per_layer": int — LayerNorm params per layer (2 LNs)
            "final_layernorm": int — final LN params
            "output_head": int — LM head params (0 if tied)
            "total": int — grand total
    """
    emdedding_dim = vocab_size * d_model 
    attention_per_layer = 4 * d_model * d_model + 4 * d_model
    ffn_per_layer = 2 * d_model * d_ff + d_ff + d_model
    layernorm_per_layer = 2 * 2 * d_model
    final_layernorm = 2 * d_model
    output_head = 0 if tie_embeddings else d_model * vocab_size
    total = emdedding_dim + num_layers * (attention_per_layer + ffn_per_layer + layernorm_per_layer)  + final_layernorm + output_head
    return {
        "embedding": emdedding_dim,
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
    """Estimate memory for parameters, gradients, and optimizer states.

    Memory components:
        - Model params: total_params * bytes_per_param
        - Gradients: same size as model params
        - Optimizer states (Adam): 2 * total_params * 4 bytes (momentum + variance in fp32)
        - Master weights (mixed precision only): total_params * 4 bytes

    For SGD optimizer: no extra states (just params + grads).
    For Adam: momentum (fp32) + variance (fp32).
    Mixed precision: model in fp16 (2 bytes), grads in fp16, master weights in fp32,
                     optimizer states in fp32.

    Args:
        total_params: Total number of parameters.
        bytes_per_param: Bytes per parameter (4 for fp32, 2 for fp16/bf16).
        optimizer: "adam" or "sgd".
        mixed_precision: Whether using mixed-precision training.

    Returns:
        Dict with keys:
            "params_bytes": int
            "gradients_bytes": int
            "optimizer_bytes": int
            "master_weights_bytes": int — (0 unless mixed_precision with fp16 params)
            "total_bytes": int
            "total_gb": float — total_bytes / (1024^3)
    """
    params_bytes = total_params * bytes_per_param
    gradients_bytes = total_params * bytes_per_param
    optimizer_bytes = 2 * total_params * 4 if optimizer == "adam" else 0
    master_weights_bytes = 0 if not mixed_precision else total_params * 4
    total_bytes = params_bytes + gradients_bytes + optimizer_bytes + master_weights_bytes
    total_gb = total_bytes*1.0 / (1024 ** 3)
    return {
        "params_bytes": params_bytes,
        "gradients_bytes": gradients_bytes,
        "optimizer_bytes": optimizer_bytes,
        "master_weights_bytes": master_weights_bytes, 
        "total_bytes": total_bytes,
        "total_gb": total_gb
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
    """Estimate activation memory for a forward pass.

    Key activations stored per layer (for backpropagation):
        - Attention input: batch_size * seq_len * d_model
        - QKV projections: 3 * batch_size * seq_len * d_model
        - Attention scores: batch_size * num_heads * seq_len * seq_len
        - Attention output (pre-projection): batch_size * seq_len * d_model
        - FFN input: batch_size * seq_len * d_model
        - FFN intermediate (after up-proj): batch_size * seq_len * d_ff
        - FFN output: batch_size * seq_len * d_model

    Total per layer = sum of above element counts * bytes_per_element

    Args:
        batch_size: Training batch size.
        seq_len: Sequence length.
        d_model: Model dimension.
        num_layers: Number of transformer layers.
        d_ff: Feed-forward intermediate size.
        num_heads: Number of attention heads.
        bytes_per_element: Bytes per activation element (2 for fp16).

    Returns:
        Dict with keys:
            "per_layer_bytes": int — activation bytes per layer
            "total_bytes": int — per_layer_bytes * num_layers
            "total_gb": float
    """
    attn_input = batch_size * seq_len * d_model
    qkv_projections = 3 * batch_size * seq_len * d_model
    attn_scores = batch_size * seq_len * seq_len
    attn_output = batch_size * seq_len * d_model
    ffn_1 = batch_size * seq_len * d_model
    ffn_2 = batch_size * seq_len * d_ff
    ffn_output = batch_size * seq_len * d_model
    total_per_layer = attn_input + qkv_projections + attn_scores + attn_output + ffn_1 + ffn_2 + ffn_output
    per_layer_bytes = total_per_layer * bytes_per_element
    return {
        "per_layer_bytes": per_layer_bytes,
        "total_bytes": per_layer_bytes * num_layers,
        "total_gb": per_layer_bytes * num_layers / 1024 ** 3,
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
    """Determine if a training configuration fits on a given GPU.

    Combines count_parameters, estimate_training_memory_bytes, and
    estimate_activation_memory_bytes to give a total memory estimate and
    compare against available GPU memory.

    Args:
        vocab_size, d_model, num_layers, d_ff, num_heads: Model config.
        batch_size, seq_len: Training config.
        gpu_memory_gb: Available GPU memory in GB.
        tie_embeddings: Whether to tie embedding weights.
        optimizer: "adam" or "sgd".
        mixed_precision: Whether using mixed precision.

    Returns:
        Dict with keys:
            "total_params": int
            "param_memory_gb": float — params + grads + optimizer + master weights
            "activation_memory_gb": float
            "total_memory_gb": float
            "gpu_memory_gb": float
            "fits": bool — whether total_memory_gb <= gpu_memory_gb
            "utilization": float — total_memory_gb / gpu_memory_gb
    """
    bytes_per_element = 4 if not mixed_precision else 2
    params = count_parameters(vocab_size, d_model, num_layers, d_ff, num_heads, tie_embeddings)
    training_memory_gb = estimate_training_memory_bytes(total_params=params['total'], bytes_per_param=bytes_per_element, optimizer=optimizer, mixed_precision=mixed_precision)
    activation_memory_gb = estimate_activation_memory_bytes(batch_size, seq_len, d_model, num_layers, d_ff, num_heads, bytes_per_element)
    total_memory = activation_memory_gb['total_gb'] + training_memory_gb['total_gb']
    fits = total_memory <= gpu_memory_gb
    utilization = total_memory / gpu_memory_gb
    return {
        "total_params": params["total"],
        "param_memory_gb": training_memory_gb["total_gb"],
        "activation_memory_gb": activation_memory_gb["total_gb"],
        "total_memory_gb": total_memory,
        "gpu_memory_gb": gpu_memory_gb,
        "fits": fits,
        "utilization": utilization
    }