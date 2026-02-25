"""
Solution 19: Mixture of Experts (MoE)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def top_k_gating(
    router_logits: torch.Tensor,
    num_experts: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-K gating weights."""
    probs = F.softmax(router_logits, dim=-1)
    top_k_weights, top_k_indices = torch.topk(probs, top_k, dim=-1)
    # Re-normalise so weights sum to 1 per token
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    return top_k_weights, top_k_indices


def load_balancing_loss(
    router_logits: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Compute the Switch-Transformer auxiliary load-balancing loss."""
    # f_i: fraction of tokens (across all top-k slots) sent to expert i
    flat_indices = expert_indices.reshape(-1)  # (num_tokens * top_k,)
    one_hot = F.one_hot(flat_indices, num_classes=num_experts).float()
    f = one_hot.mean(dim=0)  # (num_experts,)

    # P_i: mean router probability for expert i (differentiable)
    probs = F.softmax(router_logits, dim=-1)  # (num_tokens, num_experts)
    P = probs.mean(dim=0)  # (num_experts,)

    return num_experts * torch.dot(f, P)


class ExpertFFN(nn.Module):
    """Single SwiGLU expert FFN."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.W1 = nn.Linear(d_model, d_ff, bias=False)      # gate proj
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)  # up proj
        self.W2 = nn.Linear(d_ff, d_model, bias=False)      # down proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W2(F.silu(self.W1(x)) * self.W_gate(x))


class MoELayer(nn.Module):
    """Mixture of Experts feed-forward layer."""

    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2):
        super().__init__()
        assert top_k <= num_experts, "top_k cannot exceed num_experts"
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [ExpertFFN(d_model, d_ff) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original_shape = x.shape
        x_flat = x.view(-1, self.d_model)  # (T, d_model)

        router_logits = self.router(x_flat)  # (T, num_experts)
        gate_weights, expert_indices = top_k_gating(
            router_logits, self.num_experts, self.top_k
        )

        output = torch.zeros_like(x_flat)

        for i, expert in enumerate(self.experts):
            token_ids, topk_pos = (expert_indices == i).nonzero(as_tuple=True)
            if token_ids.numel() == 0:
                continue
            expert_out = expert(x_flat[token_ids])  # (n, d_model)
            weights = gate_weights[token_ids, topk_pos].unsqueeze(-1)  # (n, 1)
            output.index_add_(0, token_ids, weights * expert_out)

        aux_loss = load_balancing_loss(router_logits, expert_indices, self.num_experts)

        return output.view(original_shape), aux_loss
