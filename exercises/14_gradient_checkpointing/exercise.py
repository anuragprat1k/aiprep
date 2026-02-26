"""
Exercise 14: Gradient Checkpointing
====================================

Implement gradient checkpointing (activation recomputation) to trade compute for memory.

WHY Gradient Checkpointing matters:
    During training, the forward pass stores intermediate activations for every layer
    so that gradients can be computed during the backward pass. For large models,
    these activations dominate GPU memory usage — often 10-20x more than parameters.

    Gradient checkpointing saves memory by NOT storing certain intermediate activations.
    Instead, during the backward pass, it re-runs the forward pass for checkpointed
    segments to recompute the needed activations on-the-fly. This trades ~33% more
    compute for ~60-80% less activation memory, enabling training of much larger
    models or larger batch sizes on the same hardware.

    The key insight: you can checkpoint every sqrt(N) layers to get O(sqrt(N)) memory
    instead of O(N), with only one extra forward pass per segment.

Dependencies: torch
"""

import torch
from typing import Callable, Any


class CheckpointFunction(torch.autograd.Function):
    """Custom autograd function that recomputes forward during backward.

    Forward: Run fn(*args), save fn and args (but NOT intermediate activations).
    Backward: Recompute fn(*args), then backpropagate through the recomputed graph.

    This is the core mechanism of gradient checkpointing — by not saving
    intermediates, we reduce memory at the cost of one extra forward pass
    during backward.
    """

    @staticmethod
    def forward(ctx, fn: Callable, *args: torch.Tensor) -> torch.Tensor:
        """Run fn(*args) without saving intermediate activations.

        Steps:
            1. Save fn for backward (use ctx.fn = fn)
            2. Save input tensors (use ctx.save_for_backward(*args))
            3. Run fn(*args) inside torch.no_grad() to prevent saving intermediates
            4. Return the output

        Args:
            ctx: Autograd context object.
            fn: The function to run (e.g., a transformer layer).
            *args: Input tensors to fn.

        Returns:
            Output of fn(*args).
        """
        ctx.fn = fn
        ctx.save_for_backward(*args)
        with torch.no_grad():
            output = fn(*args)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Recompute forward, then backpropagate.

        Steps:
            1. Recover fn and saved input tensors from ctx
            2. Enable gradient computation on inputs (detach + requires_grad_)
            3. Recompute the forward pass: output = fn(*inputs) WITH grad enabled
            4. Call torch.autograd.backward(output, grad_output)
            5. Return (None, *input_grads) — None for fn, then grads for each input

        Args:
            ctx: Autograd context (has fn and saved tensors).
            grad_output: Gradient flowing back from downstream.

        Returns:
            Tuple of (None, grad_input_1, grad_input_2, ...).
            First element is None because fn is not a tensor.
        """
        fn = ctx.fn
        inputs = ctx.saved_tensors
        inputs = tuple(x.detach().requires_grad_(x.requires_grad) for x in inputs)
        with torch.enable_grad():
            output = fn(*inputs)
        torch.autograd.backward(output, grad_output)
        input_grads = tuple(x.grad if x.requires_grad else None for x in inputs)
        return (None,) + input_grads

def checkpoint(fn: Callable, *args: torch.Tensor) -> torch.Tensor:
    """Convenience wrapper for CheckpointFunction.

    Usage:
        output = checkpoint(my_layer, x)
        # Equivalent to my_layer(x), but with activation recomputation

    Args:
        fn: Function to checkpoint.
        *args: Input tensors.

    Returns:
        Output of fn(*args), with checkpointed backward pass.
    """
    return CheckpointFunction.apply(fn, *args)


def checkpointed_sequential(
    functions: list[Callable],
    segments: int,
    *args: torch.Tensor,
) -> torch.Tensor:
    """Apply a list of functions sequentially with selective checkpointing.

    Divide `functions` into `segments` groups. Each group is wrapped into
    a single checkpointed call. This gives O(segments) memory instead of
    O(len(functions)), at the cost of recomputing each segment's forward pass.

    Steps:
        1. Divide functions into `segments` roughly-equal groups
           (use chunk boundaries: for segment i, start = i*len(functions)//segments)
        2. For each group, create a composite function that applies all
           functions in the group sequentially
        3. Apply checkpoint() to each composite function

    Args:
        functions: List of callables (e.g., transformer layers).
        segments: Number of checkpoint segments.
        *args: Initial input tensors (passed to the first function).

    Returns:
        Output after applying all functions sequentially.
    """
    raise NotImplementedError()


def estimate_memory_savings(
    num_layers: int,
    activation_per_layer_mb: float,
    num_checkpointed_layers: int,
) -> dict:
    """Estimate memory savings from gradient checkpointing.

    Without checkpointing: all layers store activations.
    With checkpointing: only non-checkpointed layers store activations;
    checkpointed layers recompute during backward.

    Args:
        num_layers: Total number of layers.
        activation_per_layer_mb: Memory per layer's activations in MB.
        num_checkpointed_layers: Number of layers that are checkpointed.

    Returns:
        Dict with keys:
            "baseline_mb": float — memory without checkpointing
            "checkpointed_mb": float — memory with checkpointing
            "saved_mb": float — memory saved
            "saved_pct": float — percentage saved (0-100)
            "extra_compute_pct": float — extra compute overhead (approximate:
                num_checkpointed_layers / num_layers * 100)
    """
    raise NotImplementedError()
