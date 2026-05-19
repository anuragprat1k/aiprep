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
        ctx.rank = dist.get_rank(group)
        ctx.dim = dim
        ctx.world_size = world_size
        
        tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(tensor_list, tensor, group=group)
        return torch.cat(tensor_list, dim=dim)
        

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
        chunks = grad_output.chunk(ctx.world_size, dim=ctx.dim)
        return chunks[ctx.rank].contiguous(), None, None, None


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
        ctx.world_size = world_size
        ctx.rank = dist.get_rank(group=group)
        ctx.dim = dim
        chunked = list(tensor.chunk(world_size, dim=dim))
        chunked =[c.contiguous() for c in chunked]

        output = torch.zeros_like(chunked[0])
        dist.reduce_scatter(output, chunked, group=group)
        return output

    @staticmethod
    def backward(
        ctx: typing.Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        """All-gather the gradient (inverse of reduce-scatter).

        Returns:
            Tuple of (grad for tensor, None, None, None).
        """
        tensor_list = [torch.zeros_like(grad_output) for _ in range(ctx.world_size)]
        dist.all_gather(tensor_list, grad_output)
        grad_input = torch.cat(tensor_list, dim=ctx.dim)
        return grad_input, None, None, None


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

        softmax = e^x / sum (e^x)
        log softmax = log (e^x) - log sum e^x = x - log sum e^x
        x can blow up, what happens if we do x - xmax?
        log softmax = x - xmax - log sum e ^ (x-xmax)
        need xmax 
        need sum e^(shifted_logits)
        why does it work?
        how is k = x - log sum e^x same as k1 = x - xmax - log sum e ^ (x-xmax)
        s = e^x / sum (e^x) * e^-c / e^-c
        = e^(x-c) / sum (e^(x-c))
        log s = (x-c) - log sum (e^(x-c))

        """
        ctx.world_size = dist.get_world_size(group=group)
        ctx.group = group
        ctx.dim = dim
        logits_max = logits.max(dim=dim, keepdim=True).values
        dist.all_reduce(logits_max, op=dist.ReduceOp.MAX)
        shifted = logits - logits_max
        local_sum_exp = shifted.exp().sum(dim=dim, keepdim=True)
        dist.all_reduce(local_sum_exp, op=dist.ReduceOp.SUM)
        logsoftmax = shifted - local_sum_exp.log()
        softmax = shifted.exp() / local_sum_exp
        ctx.save_for_backward(softmax)
        return logsoftmax
        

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
        
        grad_input = grad_output - softmax * grad_output.sum
        """
        grad_output = grad_outputs[0]
        softmax = ctx.saved_tensors[0]
        grad_sum = grad_output.sum(dim=ctx.dim, keepdims=True)
        dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad_output - softmax * grad_sum, None, None


def compute_log_softmax(
    logits: torch.Tensor,
    group: dist.ProcessGroup,
    dim: int = -1,
) -> torch.Tensor:
    """Convenience wrapper for DistLogSoftmax.apply."""
    result = DistLogSoftmax.apply(logits, group, dim)
    return typing.cast(torch.Tensor, result)
