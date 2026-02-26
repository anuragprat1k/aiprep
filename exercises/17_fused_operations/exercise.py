"""
Exercise 17: Fused Operations
==============================

Implement fused kernel-style operations that combine multiple ops into one pass.

WHY Fused Operations matter:
    GPUs are often memory-bandwidth-bound, not compute-bound. Each separate
    operation (e.g., add bias, then apply GELU, then another add) requires
    reading from and writing to GPU global memory. By fusing multiple operations
    into a single pass, we read the data once, apply all transformations, and
    write once — reducing memory traffic by 2-3x.

    In practice, fused operations are implemented as custom CUDA kernels (e.g.,
    using Triton). Here we implement the LOGIC of fused operations in Python/
    PyTorch, focusing on understanding what gets fused and why.

    Common fusions in transformer training:
    - Scale + mask + softmax (attention)
    - Bias + activation function (FFN)
    - Residual add + LayerNorm (between layers)
    - Linear projection + cross-entropy loss (output head)

Dependencies: torch
"""

import torch
import torch.nn.functional as F
from typing import Optional


def fused_masked_softmax(
    scores: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Fused scale + mask + softmax for attention scores.

    In a real fused kernel, this avoids 3 separate memory round-trips
    (one for scale, one for mask, one for softmax). Instead, all three
    happen in a single pass over the data.

    Steps:
        1. If scale is provided: scores = scores * scale
        2. If mask is provided: scores = scores.masked_fill(mask == 0, -1e9)
           (mask is 1 for allowed positions, 0 for masked positions)
        3. Apply softmax along the last dimension

    Args:
        scores: Attention scores, shape (..., seq_len, seq_len).
        mask: Boolean or 0/1 mask, shape broadcastable to scores.
              1 = attend, 0 = mask out.
        scale: Scaling factor (typically 1/sqrt(d_k)).

    Returns:
        Attention weights after fused scale+mask+softmax.
    """
    if scale is not None:
        scores = scores * scale
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    # return F.softmax(scores, dim=-1)
    # return scores.exp() / scores.exp().sum(dim=-1, keepdim=True) # this will overflow
    """
    softmax = e^x / sum e^x 
    = e^x * e^c / e^c * sum e^x
    = e^ x-c / sum e^(x-c)
    """
    scores_max = scores.max(dim=-1, keepdim=True).values
    shifted = scores - scores_max
    return shifted.exp() / shifted.exp().sum(dim=-1, keepdim=True)


def fused_bias_gelu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Fused bias addition + GELU activation.

    In transformers, the FFN typically does: GELU(x @ W + b).
    The matmul (x @ W) is done separately, but bias + GELU can be fused.

    GELU approximation (tanh version):
        gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

    Or simply use torch.nn.functional.gelu for exactness.

    Steps:
        1. Add bias: y = x + bias
        2. Apply GELU: output = gelu(y)

    Args:
        x: Input tensor, shape (..., features).
        bias: Bias vector, shape (features,).

    Returns:
        Output after bias + GELU, same shape as x.
    """
    ba = x + bias
    return torch.nn.functional.gelu(ba)


def fused_residual_layernorm(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual connection + LayerNorm.

    In a transformer, between each sub-layer (attention, FFN), we do:
        hidden = residual + x          # residual connection
        normed = LayerNorm(hidden)     # normalize for next layer

    Fusing these avoids writing `hidden` to memory and reading it back.

    Steps:
        1. hidden = residual + x
        2. Compute mean and variance of hidden along last dim
        3. Normalize: normed = (hidden - mean) / sqrt(var + eps)
        4. Apply affine: normed = normed * weight + bias

    Args:
        residual: Residual tensor, shape (..., d_model).
        x: Output of sub-layer, shape (..., d_model).
        weight: LayerNorm weight, shape (d_model,).
        bias: LayerNorm bias, shape (d_model,).
        eps: Epsilon for numerical stability.

    Returns:
        Tuple of (hidden, normed):
            - hidden: residual + x (needed for next residual connection)
            - normed: LayerNorm(hidden) (input to next sub-layer)
    """
    raise NotImplementedError()


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Fused linear projection + cross-entropy loss for language modeling.

    The LM head projects hidden states to vocabulary logits, then computes
    cross-entropy loss. Naively, this materializes a (batch*seq, vocab_size)
    logits tensor which can be enormous (e.g., 32K vocab = huge memory).

    The fused approach processes in chunks: for each chunk of positions,
    compute logits and loss without materializing the full logits tensor.

    Steps:
        1. Reshape hidden to (N, d_model) where N = batch * seq_len
        2. Reshape labels to (N,)
        3. Process in chunks (e.g., chunk_size = 1024):
           a. logits_chunk = hidden_chunk @ weight.T   (chunk_size, vocab)
           b. loss_chunk = F.cross_entropy(logits_chunk, labels_chunk,
                                           ignore_index=ignore_index, reduction='sum')
           c. Accumulate loss and count of valid (non-ignored) tokens
        4. Return mean loss = total_loss / num_valid_tokens

    Args:
        hidden: Hidden states, shape (batch, seq_len, d_model).
        weight: LM head weight, shape (vocab_size, d_model). No bias.
        labels: Target token IDs, shape (batch, seq_len).
                Use ignore_index for positions to ignore.
        ignore_index: Label value to ignore in loss computation.

    Returns:
        Scalar loss tensor (mean over valid tokens).
    """
    raise NotImplementedError()
