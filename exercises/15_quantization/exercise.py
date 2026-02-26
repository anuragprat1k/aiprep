"""
Exercise 15: Quantization
=========================

Implement basic INT8 quantization techniques for neural network weights.

WHY Quantization matters:
    Large language models have billions of parameters stored in fp16/bf16 (2 bytes)
    or fp32 (4 bytes). Quantization reduces these to INT8 (1 byte) or even INT4
    (0.5 bytes), cutting memory usage by 2-4x. This enables:
    - Running larger models on smaller GPUs (e.g., 70B model on a single GPU)
    - Faster inference through reduced memory bandwidth requirements
    - Cheaper deployment at scale

    The core idea: map floating-point values to a smaller set of integer values,
    storing only the integers and a scale factor. During computation, dequantize
    back to float. The art is in minimizing the quantization error.

Key concepts:
    - Absmax quantization: symmetric, maps [-max, +max] to [-127, +127]
    - Zero-point quantization: asymmetric, maps [min, max] to [0, 255]
    - Per-channel: different scale per output channel (row) for better accuracy
    - Quantized matmul: multiply in int, accumulate in int32, scale back to float

Dependencies: torch
"""

import torch
from typing import Optional


def absmax_quantize(x: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Absmax (symmetric) quantization.

    Maps the floating-point range [-absmax, +absmax] linearly to the integer
    range [-(2^(bits-1) - 1), +(2^(bits-1) - 1)].

    Steps:
        1. Compute absmax = max(|x|)
        2. Compute scale = absmax / (2^(bits-1) - 1)
        3. Quantize: x_quant = round(x / scale)
        4. Clamp to valid range and convert to int8

    Args:
        x: Input float tensor (any shape).
        bits: Number of bits (default 8).

    Returns:
        Tuple of:
            - x_quant: Quantized tensor (torch.int8)
            - scale: Scale factor (scalar tensor)
    """
    absmax = x.abs().amax()
    lim = 2**(bits-1)-1
    scale = absmax / lim
    x_quant = torch.round(x / scale).clamp(min=-lim, max=lim).to(torch.int8)
    return x_quant, scale


def absmax_dequantize(x_quant: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize absmax-quantized tensor back to float.

    Formula: x_approx = x_quant.float() * scale

    Args:
        x_quant: Quantized int8 tensor.
        scale: Scale factor from quantization.

    Returns:
        Dequantized float tensor.
    """
    return x_quant.float() * scale


def zeropoint_quantize(x: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-point (asymmetric) quantization.

    Maps [min(x), max(x)] to [0, 2^bits - 1] using a scale and zero-point.

    Steps:
        1. Compute x_min, x_max
        2. scale = (x_max - x_min) / (2^bits - 1)
        3. zero_point = round(-x_min / scale)  (clamp to [0, 2^bits - 1])
        4. x_quant = round(x / scale + zero_point)
        5. Clamp to [0, 2^bits - 1] and convert to uint8

    Args:
        x: Input float tensor.
        bits: Number of bits (default 8).

    Returns:
        Tuple of:
            - x_quant: Quantized tensor (torch.uint8)
            - scale: Scale factor (scalar tensor)
            - zero_point: Zero point (scalar tensor)
    """
    x_min, x_max = x.amin(), x.amax()
    qmax = 2 ** bits - 1
    scale = (x_max-x_min) / qmax
    zp = torch.round(-x_min/scale)
    x_quant = torch.round(x/scale + zp).clamp(min=0, max=qmax).to(torch.uint8)
    return x_quant, scale, zp


def zeropoint_dequantize(
    x_quant: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
) -> torch.Tensor:
    """Dequantize zero-point-quantized tensor.

    Formula: x_approx = (x_quant.float() - zero_point) * scale

    Args:
        x_quant: Quantized uint8 tensor.
        scale: Scale factor.
        zero_point: Zero point offset.

    Returns:
        Dequantized float tensor.
    """
    return (x_quant.float() - zero_point) * scale


def per_channel_absmax_quantize(
    weight: torch.Tensor,
    bits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel (per-row) absmax quantization for weight matrices.

    Instead of one global scale, compute a separate scale for each output
    channel (row). This significantly improves accuracy for weight matrices
    where different rows may have very different magnitude ranges.

    Steps:
        1. For each row: compute absmax and scale independently
        2. Quantize each row with its own scale
        3. Return quantized weight (int8) and scales (one per row)

    Args:
        weight: Weight matrix of shape (out_features, in_features).
        bits: Number of bits.

    Returns:
        Tuple of:
            - weight_quant: Quantized weight (int8), same shape
            - scales: Per-row scale factors, shape (out_features, 1)
    """
    raise NotImplementedError()


def quantized_matmul(
    x: torch.Tensor,
    weight_quant: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Simulate a quantized matrix multiplication.

    In real hardware, INT8 matmul is done in integer arithmetic. Here we
    simulate it: dequantize the weight, then do float matmul.

    Steps:
        1. Dequantize weight: weight_float = weight_quant.float() * scales
        2. Compute output = x @ weight_float.T
        3. Add bias if provided

    Args:
        x: Input activations, shape (..., in_features), float.
        weight_quant: Quantized weight, shape (out_features, in_features), int8.
        scales: Per-channel scales, shape (out_features, 1).
        bias: Optional bias, shape (out_features,).

    Returns:
        Output tensor, shape (..., out_features).
    """
    raise NotImplementedError()
