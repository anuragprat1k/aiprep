"""
Exercise 25: Distributed Autograd — autograd.Function + dist Ops
=================================================================

Drill the pattern of wrapping torch.distributed collective operations in
torch.autograd.Function so that gradients flow correctly through distributed
communication boundaries.

KEY PATTERNS:
    - Forward: call dist collective (all_gather, reduce_scatter, all_reduce)
    - Backward: call the "inverse" dist collective to route gradients
    - save_for_backward: save anything needed for the backward (softmax, group, dim, rank)
    - ctx attributes: store non-tensor metadata (group, dim, rank, world_size) on ctx directly

Dependencies: torch, torch.distributed
"""

from __future__ import annotations

import typing

import torch
import torch.distributed as dist


class AllGatherAutograd(torch.autograd.Function):
    """All-gather with autograd support.

    Forward: all_gather tensors from all ranks and concatenate along a given dim.
    Backward: slice out only this rank's chunk of the upstream gradient.

    This is needed because all_gather is not differentiable by default.
    """

    @staticmethod
    def forward(
        ctx: typing.Any,
        tensor: torch.Tensor,
        group: dist.ProcessGroup,
        world_size: int,
        dim: int = 0,
    ) -> torch.Tensor:
        """All-gather and concatenate along dim.

        Args:
            ctx: Autograd context.
            tensor: Local tensor to gather.
            group: Process group.
            world_size: Number of ranks in the group.
            dim: Dimension to concatenate along.

        Returns:
            Concatenated tensor from all ranks along dim.
        """
        raise NotImplementedError("TODO: all_gather, cat, save ctx info")

    @staticmethod
    def backward(
        ctx: typing.Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        """Slice out this rank's chunk from the full gradient.

        The gradient of all_gather's concat is just taking the local slice.

        Returns:
            Tuple of (grad for tensor, None, None, None) matching forward args.
        """
        raise NotImplementedError("TODO: chunk grad_output, return local chunk")


class ReduceScatterAutograd(torch.autograd.Function):
    """Reduce-scatter with autograd support.

    Forward: reduce-scatter (sum across ranks, scatter chunks).
    Backward: all-gather the upstream gradient (inverse of reduce-scatter).
    """

    @staticmethod
    def forward(
        ctx: typing.Any,
        tensor: torch.Tensor,
        group: dist.ProcessGroup,
        world_size: int,
        dim: int = 0,
    ) -> torch.Tensor:
        """Reduce-scatter along dim.

        Split the tensor into world_size chunks along dim, then reduce-scatter.

        Args:
            ctx: Autograd context.
            tensor: Input tensor to split and reduce-scatter.
            group: Process group.
            world_size: Number of ranks.
            dim: Dimension to split along.

        Returns:
            This rank's chunk after reduction. Shape is tensor.shape with
            dim divided by world_size.
        """
        raise NotImplementedError("TODO: chunk, reduce_scatter, save ctx info")

    @staticmethod
    def backward(
        ctx: typing.Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        """All-gather the gradient (inverse of reduce-scatter).

        Returns:
            Tuple of (grad for tensor, None, None, None).
        """
        raise NotImplementedError("TODO: all_gather grad_output, cat")


class DistLogSoftmax(torch.autograd.Function):
    """Context-parallel log-softmax with autograd support.

    The softmax dimension is sharded across ranks. Each rank holds a chunk
    of the logits along that dimension.

    Forward algorithm:
        1. local_max = logits.max(dim=dim)
        2. global_max = all_reduce(local_max, op=MAX)
        3. shifted = logits - global_max
        4. local_exp_sum = shifted.exp().sum(dim=dim)
        5. global_exp_sum = all_reduce(local_exp_sum, op=SUM)
        6. log_softmax = shifted - log(global_exp_sum)
        7. softmax = shifted.exp() / global_exp_sum  (save for backward)

    Backward:
        d_logits = grad_output - softmax * all_reduce(grad_output.sum(dim=dim), op=SUM)
    """

    @staticmethod
    def forward(
        ctx: typing.Any,
        logits: torch.Tensor,
        group: dist.ProcessGroup,
        dim: int = -1,
    ) -> torch.Tensor:
        """Compute distributed log-softmax.

        Args:
            ctx: Autograd context.
            logits: Local logits chunk for this rank.
            group: Process group for the sharded dimension.
            dim: The dimension that is sharded (and over which softmax is computed).

        Returns:
            Local log-softmax values (same shape as logits).
        """
        raise NotImplementedError("TODO: implement distributed log-softmax forward")

    @staticmethod
    def backward(
        ctx: typing.Any,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        """Compute gradient of distributed log-softmax.

        The gradient of log_softmax(x)_i w.r.t. x_j is:
            delta_ij - softmax(x)_j
        times the upstream gradient, summed appropriately.

        In distributed form:
            grad_input = grad_output - softmax * all_reduce(sum(grad_output, dim), SUM)

        Returns:
            Tuple of (grad for logits, None, None).
        """
        raise NotImplementedError("TODO: implement distributed log-softmax backward")


def compute_log_softmax(
    logits: torch.Tensor,
    group: dist.ProcessGroup,
    dim: int = -1,
) -> torch.Tensor:
    """Convenience wrapper for DistLogSoftmax.apply."""
    result = DistLogSoftmax.apply(logits, group, dim)
    return typing.cast(torch.Tensor, result)
