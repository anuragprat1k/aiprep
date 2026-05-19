"""
Exercise 01 (NumPy): Tensor Operations
======================================

Pure-NumPy port of the foundational tensor-op drills used throughout
transformer architectures: softmax, LayerNorm, RMSNorm, and a broadcasting
batched matmul.

No torch, no autograd — these are forward-only numerically-defined ops, so
plain NumPy arrays replace torch tensors 1:1.

torch -> numpy cheat-sheet:
    x.max(dim=d, keepdim=True).values   ->  np.max(x, axis=d, keepdims=True)
    x.mean(dim=dims, keepdim=True)      ->  np.mean(x, axis=dims, keepdims=True)
    x.var(dim, unbiased=False)          ->  np.var(x, axis=dims, keepdims=True)
    x.pow(2)                            ->  x ** 2
    torch.matmul(A, B)                  ->  A @ B  (np.matmul, broadcasts)

Dependencies: numpy
"""

import numpy as np


def softmax(x: np.ndarray, dim: int = -1) -> np.ndarray:
    """Compute numerically stable softmax.

    The naive formula softmax(x)_i = exp(x_i) / sum(exp(x_j)) is numerically
    unstable because exp(x) can overflow for large x or underflow for very
    negative x.

    The trick: subtract max(x) from all elements before exponentiating.
    This doesn't change the result (prove this!) but prevents overflow.

    Formula:
        softmax(x)_i = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))

    Args:
        x: Input array of any shape.
        dim: Axis along which to compute softmax.

    Returns:
        Array of same shape as x with softmax applied along dim.
        Each slice along dim should sum to 1.0.
    """
    raise NotImplementedError("Implement softmax")


def layer_norm(
    x: np.ndarray,
    normalized_shape: tuple,
    weight: np.ndarray = None,
    bias: np.ndarray = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """Apply Layer Normalization.

    Layer normalization normalizes across the last len(normalized_shape)
    dimensions. For a transformer with hidden_size=768, normalized_shape would
    typically be (768,) and normalization happens across the last dimension.

    Steps:
        1. Compute mean and (biased / population) variance across the
           normalized dimensions.
        2. Normalize: x_hat = (x - mean) / sqrt(variance + eps)
        3. If weight and bias are provided, apply affine transform:
           output = weight * x_hat + bias

    Note: use the *biased* variance (divide by N, not N-1) — this matches
    torch's F.layer_norm and is numpy's np.var default.

    The eps term prevents division by zero when variance is very small.

    Args:
        x: Input array. Shape: (..., *normalized_shape)
        normalized_shape: Tuple of ints — the shape of the dimensions to
                          normalize over (always the trailing dims of x).
        weight: Optional learnable scale parameter. Shape: normalized_shape.
        bias: Optional learnable shift parameter. Shape: normalized_shape.
        eps: Small constant for numerical stability.

    Returns:
        Normalized array of same shape as x.

    Example:
        >>> x = np.random.randn(2, 3, 768)
        >>> out = layer_norm(x, (768,))  # normalizes over last dim
        >>> out.shape
        (2, 3, 768)
    """
    raise NotImplementedError("Implement layer_norm")


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply Root Mean Square Layer Normalization (used in LLaMA, Gemma, etc.).

    RMS Norm is a simplification of Layer Norm that removes the mean-centering
    step. It only rescales by the root-mean-square of the activations.
    This is computationally cheaper and works well in practice.

    Formula:
        rms(x) = sqrt(mean(x^2) + eps)
        output = (x / rms(x)) * weight

    The mean is computed over the last dimension (the hidden dimension).

    Args:
        x: Input array. Shape: (..., hidden_size)
        weight: Scale parameter. Shape: (hidden_size,)
        eps: Small constant for numerical stability.

    Returns:
        Normalized array of same shape as x.

    Reference:
        "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
    """
    raise NotImplementedError("Implement rms_norm")


def batched_matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Perform batched matrix multiplication with broadcasting support.

    This should handle:
    - 2D x 2D: standard matrix multiply
    - 3D x 3D: batched matmul (batch dims must match or be broadcastable)
    - Higher dimensions: treat all leading dimensions as batch dimensions

    Use np.matmul or the @ operator (both broadcast leading batch dims).

    Args:
        A: Array of shape (..., m, k)
        B: Array of shape (..., k, n)

    Returns:
        Array of shape (..., m, n) where ... is the broadcast of the
        batch dimensions of A and B.

    Examples:
        >>> A = np.random.randn(2, 3, 4)
        >>> B = np.random.randn(2, 4, 5)
        >>> batched_matrix_multiply(A, B).shape
        (2, 3, 5)

        >>> A = np.random.randn(1, 3, 4)  # batch=1 broadcasts
        >>> B = np.random.randn(5, 4, 2)
        >>> batched_matrix_multiply(A, B).shape
        (5, 3, 2)
    """
    raise NotImplementedError("Implement batched_matrix_multiply")
