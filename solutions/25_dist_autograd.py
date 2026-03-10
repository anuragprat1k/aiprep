"""
Solutions for Exercise 25: Distributed Autograd
"""

from __future__ import annotations

import typing

import torch
import torch.distributed as dist


class AllGatherAutograd(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: typing.Any,
        tensor: torch.Tensor,
        group: dist.ProcessGroup,
        world_size: int,
        dim: int = 0,
    ) -> torch.Tensor:
        ctx.dim = dim
        ctx.rank = dist.get_rank(group)
        ctx.world_size = world_size
        ctx.group = group

        tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(tensor_list, tensor, group=group)
        return torch.cat(tensor_list, dim=dim)

    @staticmethod
    def backward(
        ctx: typing.Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        chunks = grad_output.chunk(ctx.world_size, dim=ctx.dim)
        return chunks[ctx.rank].contiguous(), None, None, None


class ReduceScatterAutograd(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: typing.Any,
        tensor: torch.Tensor,
        group: dist.ProcessGroup,
        world_size: int,
        dim: int = 0,
    ) -> torch.Tensor:
        ctx.dim = dim
        ctx.world_size = world_size
        ctx.group = group

        chunks = list(tensor.chunk(world_size, dim=dim))
        chunks = [c.contiguous() for c in chunks]
        output = torch.zeros_like(chunks[0])
        dist.reduce_scatter(output, chunks, group=group)
        return output

    @staticmethod
    def backward(
        ctx: typing.Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        tensor_list = [torch.zeros_like(grad_output) for _ in range(ctx.world_size)]
        dist.all_gather(tensor_list, grad_output, group=ctx.group)
        return torch.cat(tensor_list, dim=ctx.dim), None, None, None


class DistLogSoftmax(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: typing.Any,
        logits: torch.Tensor,
        group: dist.ProcessGroup,
        dim: int = -1,
    ) -> torch.Tensor:
        logit_max = logits.max(dim=dim, keepdim=True).values
        dist.all_reduce(logit_max, op=dist.ReduceOp.MAX, group=group)

        shifted = logits - logit_max

        exp_sum = shifted.exp().sum(dim=dim, keepdim=True)
        dist.all_reduce(exp_sum, op=dist.ReduceOp.SUM, group=group)

        softmax = shifted.exp() / exp_sum
        log_softmax = shifted - exp_sum.log()

        ctx.save_for_backward(softmax)
        ctx.dim = dim
        ctx.group = group

        return log_softmax

    @staticmethod
    def backward(
        ctx: typing.Any,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        grad_output = grad_outputs[0]
        (softmax,) = ctx.saved_tensors
        dim = ctx.dim
        group = ctx.group

        grad_sum = grad_output.sum(dim=dim, keepdim=True)
        dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM, group=group)

        grad_input = grad_output - softmax * grad_sum
        return grad_input, None, None


def compute_log_softmax(
    logits: torch.Tensor,
    group: dist.ProcessGroup,
    dim: int = -1,
) -> torch.Tensor:
    result = DistLogSoftmax.apply(logits, group, dim)
    return typing.cast(torch.Tensor, result)
