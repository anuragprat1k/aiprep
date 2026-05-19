"""
Solution 01 (NumPy): Tensor Operations

Pure-NumPy port. Key torch -> numpy mappings:
    x.max(dim,keepdim=True).values  ->  np.max(x, axis, keepdims=True)
    x.var(dim, unbiased=False)      ->  np.var(x, axis, keepdims=True)  (biased)
    torch.matmul(A, B)              ->  A @ B
"""

import numpy as np


def softmax(x: np.ndarray, dim: int = -1) -> np.ndarray:
    """Compute numerically stable softmax."""
    # Subtract max for numerical stability
    x_max = np.max(x, axis=dim, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=dim, keepdims=True)


def layer_norm(
    x: np.ndarray,
    normalized_shape: tuple,
    weight: np.ndarray = None,
    bias: np.ndarray = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """Apply Layer Normalization."""
    # normalized_shape corresponds to the trailing dims of x
    num_dims = len(normalized_shape)
    dims = tuple(range(-num_dims, 0))

    # Mean and biased (population) variance over the normalized dimensions
    mean = np.mean(x, axis=dims, keepdims=True)
    var = np.var(x, axis=dims, keepdims=True)  # np.var is biased by default

    x_hat = (x - mean) / np.sqrt(var + eps)

    if weight is not None:
        x_hat = x_hat * weight
    if bias is not None:
        x_hat = x_hat + bias

    return x_hat


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply Root Mean Square Layer Normalization."""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def batched_matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Perform batched matrix multiplication with broadcasting support."""
    return np.matmul(A, B)
