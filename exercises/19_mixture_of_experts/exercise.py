"""
Exercise 19: Mixture of Experts (MoE)
======================================

Implement the core components of a Mixture of Experts layer as used in
modern sparse LLMs such as Mixtral-8x7B, Switch Transformer, and DeepSeek-V2.

Key idea: instead of running every token through one large dense FFN, a router
dispatches each token to only the top-K (usually 1 or 2) of N expert FFNs.
This gives the model N times more parameters while only activating a fraction
of them per token — dramatically improving parameter efficiency.

Components you will implement:
    1. top_k_gating          – router logic: select top-K experts per token
    2. load_balancing_loss   – auxiliary loss to prevent expert collapse
    3. ExpertFFN             – a single SwiGLU feed-forward expert
    4. MoELayer              – full MoE layer combining routing + experts

Dependencies: torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def top_k_gating(
    router_logits: torch.Tensor,
    num_experts: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-K gating weights for mixture-of-experts routing.

    For each token, select the top-K experts and return normalised gating
    weights (so they sum to 1) together with the corresponding expert indices.

    Steps:
        1. Apply softmax over the expert dimension to get probabilities.
        2. Select the top-K probabilities and their indices with torch.topk.
        3. Re-normalise the K selected weights so they sum to 1 per token
           (divide each weight vector by its own sum).

    Args:
        router_logits: Raw logits from the router linear layer.
                       Shape: (num_tokens, num_experts)
        num_experts: Total number of expert networks.
        top_k: Number of experts each token is routed to (typically 1 or 2).

    Returns:
        A tuple of:
        - gate_weights: Re-normalised weights for the selected experts.
                        Shape: (num_tokens, top_k). Rows sum to 1.
        - expert_indices: Indices of the selected experts (values in
                          [0, num_experts)). Shape: (num_tokens, top_k)

    Example:
        >>> logits = torch.tensor([[2.0, 1.0, 0.5, 0.1]])
        >>> weights, indices = top_k_gating(logits, num_experts=4, top_k=2)
        >>> weights.shape
        torch.Size([1, 2])
        >>> weights.sum(dim=-1)
        tensor([1.0000])
    """
    raise NotImplementedError()


def load_balancing_loss(
    router_logits: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Compute the auxiliary load-balancing loss from Switch Transformers.

    Without an explicit load-balancing signal, the router collapses: a handful
    of experts receive almost all tokens and the rest are never trained.
    This loss penalises imbalanced routing while keeping the gradient flowing
    through the differentiable router probabilities.

    Formula (Fedus et al., 2021):
        L_aux = num_experts * Σ_i  f_i * P_i

    Where:
        f_i = fraction of tokens dispatched to expert i
              (derived from expert_indices — NOT differentiable)
        P_i = mean router softmax probability assigned to expert i
              (derived from router_logits — differentiable, carries gradient)

    Steps:
        1. Compute f_i:
           - One-hot-encode expert_indices (flatten top-K assignments first).
           - Average the one-hot matrix over all assignments → shape (num_experts,).
        2. Compute P_i:
           - Apply softmax to router_logits.
           - Average over the token dimension → shape (num_experts,).
        3. Return  num_experts * dot(f, P).

    Args:
        router_logits: Raw router logits. Shape: (num_tokens, num_experts)
        expert_indices: Expert assignments from top_k_gating.
                        Shape: (num_tokens, top_k)
        num_experts: Total number of expert networks.

    Returns:
        Scalar auxiliary loss tensor.

    Reference:
        Fedus et al., "Switch Transformers: Scaling to Trillion Parameter
        Models with Simple and Efficient Sparsity", NeurIPS 2022.
    """
    raise NotImplementedError()


class ExpertFFN(nn.Module):
    """A single expert feed-forward network using SwiGLU activation.

    Each expert is an independent FFN with the gated architecture used in
    Mistral, LLaMA-2, and Mixtral:

        output = W2( silu(W1(x)) * W_gate(x) )

    The gate branch (W1 → SiLU) acts as a learned multiplicative mask over
    the value branch (W_gate), giving the network more expressive power than
    a plain two-layer FFN without adding depth.

    All three linear layers have no bias term (standard for modern LLMs).
    """

    def __init__(self, d_model: int, d_ff: int):
        """Initialise a SwiGLU expert.

        Create three bias-free linear projections:
            W1      (gate proj): d_model → d_ff
            W_gate  (up proj):   d_model → d_ff
            W2      (down proj): d_ff    → d_model

        Args:
            d_model: Input and output dimension.
            d_ff: Intermediate (hidden) dimension; typically 4 * d_model.
        """
        super().__init__()
        raise NotImplementedError()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Compute: W2( silu(W1(x)) * W_gate(x) )

        Args:
            x: Input tensor. Shape: (*, d_model)

        Returns:
            Output tensor. Shape: (*, d_model)
        """
        raise NotImplementedError()


class MoELayer(nn.Module):
    """Mixture of Experts feed-forward layer.

    Replaces a dense transformer FFN with N expert FFNs. Processing pipeline
    for a single forward pass:

        1. Flatten (batch, seq_len, d_model) → (T, d_model)  where T = B * S
        2. router linear → logits (T, num_experts)
        3. top_k_gating  → gate_weights (T, top_k), expert_indices (T, top_k)
        4. For each expert i:
             a. Find which tokens are assigned to expert i.
             b. Run expert i on those tokens in one batched call.
             c. Weight each output by the corresponding gate weight.
             d. Scatter-add weighted outputs into the result buffer.
        5. Compute load_balancing_loss.
        6. Reshape output back to (batch, seq_len, d_model).
        7. Return (output, aux_loss).

    The router is a single bias-free linear layer: Linear(d_model, num_experts).

    Architecture:
        router:  Linear(d_model, num_experts, bias=False)
        experts: ModuleList of `num_experts` ExpertFFN instances
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
    ):
        """Initialise the MoE layer.

        Args:
            d_model: Model (embedding) dimension.
            d_ff: Expert intermediate dimension (typically 4 * d_model).
            num_experts: Total number of expert networks.
            top_k: Experts activated per token. Must be ≤ num_experts.

        Raises:
            AssertionError: If top_k > num_experts.
        """
        super().__init__()
        assert top_k <= num_experts, "top_k cannot exceed num_experts"
        raise NotImplementedError()

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the MoE layer.

        Follow the pipeline described in the class docstring.

        Hint for step 4 (dispatching tokens to experts):
            For expert i, find rows where any column of expert_indices equals i:
                token_ids, topk_pos = (expert_indices == i).nonzero(as_tuple=True)
            Then run the expert on x_flat[token_ids] and accumulate:
                output.index_add_(0, token_ids, weights * expert_output)

        Args:
            x: Input tensor. Shape: (batch, seq_len, d_model)
               or (num_tokens, d_model) for pre-flattened input.

        Returns:
            A tuple of:
            - output: Same shape as x.
            - aux_loss: Scalar load-balancing loss (add to training loss
                        scaled by a small coefficient, e.g. 1e-2).
        """
        raise NotImplementedError()
