"""
Solution 15: Quantization
"""

import torch
from typing import Optional


def absmax_quantize(x, bits=8):
    qmax = 2 ** (bits - 1) - 1
    absmax = x.abs().max()
    scale = absmax / qmax
    x_quant = torch.round(x / scale).clamp(-qmax, qmax).to(torch.int8)
    return x_quant, scale


def absmax_dequantize(x_quant, scale):
    return x_quant.float() * scale


def zeropoint_quantize(x, bits=8):
    qmax = 2 ** bits - 1
    x_min = x.min()
    x_max = x.max()
    scale = (x_max - x_min) / qmax
    zero_point = torch.round(-x_min / scale).clamp(0, qmax)
    x_quant = torch.round(x / scale + zero_point).clamp(0, qmax).to(torch.uint8)
    return x_quant, scale, zero_point


def zeropoint_dequantize(x_quant, scale, zero_point):
    return (x_quant.float() - zero_point) * scale


def per_channel_absmax_quantize(weight, bits=8):
    qmax = 2 ** (bits - 1) - 1
    # Per-row absmax: shape (out_features, 1)
    absmax = weight.abs().amax(dim=1, keepdim=True)
    scales = absmax / qmax
    weight_quant = torch.round(weight / scales).clamp(-qmax, qmax).to(torch.int8)
    return weight_quant, scales


def quantized_matmul(x, weight_quant, scales, bias=None):
    # Dequantize weight
    weight_float = weight_quant.float() * scales
    # Matmul: x @ weight^T
    output = x @ weight_float.T
    if bias is not None:
        output = output + bias
    return output
