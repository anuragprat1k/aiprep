"""
Exercise 01: Tensor Operations
==============================

Implement fundamental tensor operations used throughout transformer architectures.
These are building blocks you'll see in every LLM — understanding them deeply
is essential for debugging, optimizing, and extending models.

Dependencies: torch, numpy (torch only needed for these exercises)
"""

import torch


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute numerically stable softmax.

    The naive formula softmax(x)_i = exp(x_i) / sum(exp(x_j)) is numerically
    unstable because exp(x) can overflow for large x or underflow for very
    negative x.

    The trick: subtract max(x) from all elements before exponentiating.
    This doesn't change the result (prove this!) but prevents overflow.

    Formula:
        softmax(x)_i = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))

    Args:
        x: Input tensor of any shape.
        dim: Dimension along which to compute softmax.

    Returns:
        Tensor of same shape as x with softmax applied along dim.
        Each slice along dim should sum to 1.0.
    """
    x_max = x.max(dim=dim, keepdim=True).values   # max returns both values and indices tensors 
    # x is a, b, c, x_max is a, 1, c. When we do x-x_max, latter is broadcasted
    x_exp = torch.exp(x - x_max)
    return x_exp / torch.sum(x_exp, dim=dim, keepdim=True)


def layer_norm(
    x: torch.Tensor,
    normalized_shape: tuple,
    weight: torch.Tensor = None,
    bias: torch.Tensor = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Apply Layer Normalization.

    Layer normalization normalizes across the last len(normalized_shape) dimensions.
    For a transformer with hidden_size=768, normalized_shape would typically be (768,)
    and normalization happens across the last dimension.

    Steps:
        1. Compute mean and variance across the normalized dimensions.
        2. Normalize: x_hat = (x - mean) / sqrt(variance + eps)
        3. If weight and bias are provided, apply affine transform:
           output = weight * x_hat + bias
    
    x_mean, x_var = x.mean(dim=normalized_shape, keepdim=True), x.var(dim=normalized_shape, keepdim=True)
    x_hat = (x - x_mean) / torch.sqrt(x_var + eps)
    return weight * x_hat + bias

    The eps term prevents division by zero when variance is very small.

    Args:
        x: Input tensor. Shape: (..., *normalized_shape)
        normalized_shape: Tuple of ints — the shape of the dimensions to normalize over
                         (these are always the trailing dimensions of x).
        weight: Optional learnable scale parameter. Shape: normalized_shape.
        bias: Optional learnable shift parameter. Shape: normalized_shape.
        eps: Small constant for numerical stability.

    Returns:
        Normalized tensor of same shape as x.

    Example:
        >>> x = torch.randn(2, 3, 768)
        >>> out = layer_norm(x, (768,))  # normalizes over last dim
        >>> out.shape
        torch.Size([2, 3, 768])
    """
    num_dims = len(normalized_shape)
    dims = tuple(range(-num_dims, 0))
    x_mean, x_var = x.mean(dim=dims, keepdim=True), x.var(dim=dims, unbiased=False, keepdim=True)
    x_hat = (x - x_mean) / torch.sqrt(x_var + eps)
    if weight is not None:
        x_hat = weight * x_hat
    if bias is not None:
        x_hat = x_hat + bias
    return x_hat


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Apply Root Mean Square Layer Normalization (used in LLaMA, Gemma, etc.).

    RMS Norm is a simplification of Layer Norm that removes the mean-centering
    step. It only rescales by the root-mean-square of the activations.
    This is computationally cheaper and works well in practice.

    Formula:
        rms(x) = sqrt(mean(x^2) + eps)
        output = (x / rms(x)) * weight

    The mean is computed over the last dimension (the hidden dimension).

    Args:
        x: Input tensor. Shape: (..., hidden_size)
        weight: Scale parameter. Shape: (hidden_size,)
        eps: Small constant for numerical stability.

    Returns:
        Normalized tensor of same shape as x.

    Reference:
        "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
    """
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms * weight


def batched_matrix_multiply(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Perform batched matrix multiplication with broadcasting support.

    This should handle:
    - 2D x 2D: standard matrix multiply
    - 3D x 3D: batched matmul (batch dimensions must match or be broadcastable)
    - Higher dimensions: treat all leading dimensions as batch dimensions

    Do NOT use torch.bmm (it doesn't support broadcasting).
    Use torch.matmul or the @ operator, or implement from torch.einsum.

    Args:
        A: Tensor of shape (..., m, k)
        B: Tensor of shape (..., k, n)

    Returns:
        Tensor of shape (..., m, n) where ... is the broadcast of the
        batch dimensions of A and B.

    Examples:
        >>> A = torch.randn(2, 3, 4)
        >>> B = torch.randn(2, 4, 5)
        >>> batched_matrix_multiply(A, B).shape
        torch.Size([2, 3, 5])

        >>> A = torch.randn(1, 3, 4)  # batch=1 broadcasts
        >>> B = torch.randn(5, 4, 2)
        >>> batched_matrix_multiply(A, B).shape
        torch.Size([5, 3, 2])
    """
    return torch.matmul(A, B)
