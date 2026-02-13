"""
Solution 01: Tensor Operations
"""

import torch


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute numerically stable softmax."""
    # Subtract max for numerical stability
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def layer_norm(
    x: torch.Tensor,
    normalized_shape: tuple,
    weight: torch.Tensor = None,
    bias: torch.Tensor = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Apply Layer Normalization."""
    # Determine which dimensions to normalize over
    # normalized_shape corresponds to the trailing dims of x
    num_dims = len(normalized_shape)
    dims = tuple(range(-num_dims, 0))

    # Compute mean and variance over the normalized dimensions
    mean = x.mean(dim=dims, keepdim=True)
    var = x.var(dim=dims, unbiased=False, keepdim=True)

    # Normalize
    x_hat = (x - mean) / torch.sqrt(var + eps)

    # Apply affine transform if provided
    if weight is not None:
        x_hat = x_hat * weight
    if bias is not None:
        x_hat = x_hat + bias

    return x_hat


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Apply Root Mean Square Layer Normalization."""
    # Compute RMS over the last dimension
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    # Normalize and scale
    return (x / rms) * weight


def batched_matrix_multiply(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Perform batched matrix multiplication with broadcasting support."""
    return torch.matmul(A, B)
