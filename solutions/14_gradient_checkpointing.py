"""
Solution 14: Gradient Checkpointing
"""

import torch
from typing import Callable


class CheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fn, *args):
        ctx.fn = fn
        ctx.save_for_backward(*args)
        with torch.no_grad():
            output = fn(*args)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        fn = ctx.fn
        inputs = ctx.saved_tensors
        # Detach and re-enable gradients for recomputation
        inputs = tuple(x.detach().requires_grad_(x.requires_grad) for x in inputs)
        with torch.enable_grad():
            output = fn(*inputs)
        torch.autograd.backward(output, grad_output)
        input_grads = tuple(x.grad if x.requires_grad else None for x in inputs)
        return (None,) + input_grads


def checkpoint(fn, *args):
    return CheckpointFunction.apply(fn, *args)


def checkpointed_sequential(functions, segments, *args):
    n = len(functions)
    # Build segment boundaries
    def get_segment(start, end):
        def run(*inputs):
            x = inputs[0]
            for fn in functions[start:end]:
                x = fn(x)
            return x
        return run

    x = args[0]
    for i in range(segments):
        start = i * n // segments
        end = (i + 1) * n // segments
        if start == end:
            continue
        segment_fn = get_segment(start, end)
        x = checkpoint(segment_fn, x)
    return x


def estimate_memory_savings(
    num_layers: int,
    activation_per_layer_mb: float,
    num_checkpointed_layers: int,
) -> dict:
    baseline_mb = num_layers * activation_per_layer_mb
    non_checkpointed = num_layers - num_checkpointed_layers
    checkpointed_mb = non_checkpointed * activation_per_layer_mb
    saved_mb = baseline_mb - checkpointed_mb
    saved_pct = (saved_mb / baseline_mb) * 100 if baseline_mb > 0 else 0.0
    extra_compute_pct = (num_checkpointed_layers / num_layers) * 100 if num_layers > 0 else 0.0

    return {
        "baseline_mb": baseline_mb,
        "checkpointed_mb": checkpointed_mb,
        "saved_mb": saved_mb,
        "saved_pct": saved_pct,
        "extra_compute_pct": extra_compute_pct,
    }
