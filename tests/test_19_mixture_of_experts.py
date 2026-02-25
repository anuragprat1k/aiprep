"""
Tests for Exercise 19: Mixture of Experts (MoE)

Tests validate routing correctness, load-balancing loss, expert FFN behaviour,
and the full MoE layer end-to-end.
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("19_mixture_of_experts")
top_k_gating = _mod.top_k_gating
load_balancing_loss = _mod.load_balancing_loss
ExpertFFN = _mod.ExpertFFN
MoELayer = _mod.MoELayer


# ============================================================================
# top_k_gating
# ============================================================================


class TestTopKGating:
    """Tests for the top_k_gating routing function."""

    def test_output_shapes_top1(self):
        """gate_weights and expert_indices have shape (T, 1) for top_k=1."""
        logits = torch.randn(8, 4)
        weights, indices = top_k_gating(logits, num_experts=4, top_k=1)
        assert weights.shape == (8, 1)
        assert indices.shape == (8, 1)

    def test_output_shapes_top2(self):
        """gate_weights and expert_indices have shape (T, 2) for top_k=2."""
        logits = torch.randn(8, 4)
        weights, indices = top_k_gating(logits, num_experts=4, top_k=2)
        assert weights.shape == (8, 2)
        assert indices.shape == (8, 2)

    def test_weights_sum_to_one(self, tolerance):
        """Gating weights for each token must sum to 1."""
        logits = torch.randn(16, 8)
        weights, _ = top_k_gating(logits, num_experts=8, top_k=2)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(16), **tolerance)

    def test_weights_non_negative(self):
        """Gating weights must be non-negative (they come from softmax)."""
        logits = torch.randn(16, 8)
        weights, _ = top_k_gating(logits, num_experts=8, top_k=2)
        assert (weights >= 0).all()

    def test_expert_indices_in_range(self):
        """Expert indices must be in [0, num_experts)."""
        logits = torch.randn(16, 6)
        _, indices = top_k_gating(logits, num_experts=6, top_k=2)
        assert (indices >= 0).all()
        assert (indices < 6).all()

    def test_selects_highest_prob_experts(self, tolerance):
        """The selected experts correspond to the highest softmax probabilities."""
        # Craft logits so expert 0 has the highest prob, expert 1 the second highest
        logits = torch.tensor([[10.0, 5.0, 0.0, -5.0]])
        weights, indices = top_k_gating(logits, num_experts=4, top_k=2)
        sorted_indices = indices[0].sort().values
        assert sorted_indices[0].item() == 0
        assert sorted_indices[1].item() == 1

    def test_top_k_equal_num_experts(self, tolerance):
        """When top_k == num_experts, weights equal full softmax probabilities."""
        logits = torch.randn(4, 3)
        weights, indices = top_k_gating(logits, num_experts=3, top_k=3)
        full_probs = F.softmax(logits, dim=-1)
        # Gather in the order returned by topk
        reordered = torch.gather(full_probs, 1, indices)
        assert torch.allclose(weights, reordered, **tolerance)

    def test_top1_weight_is_one(self, tolerance):
        """With top_k=1 the single weight must be exactly 1.0."""
        logits = torch.randn(10, 5)
        weights, _ = top_k_gating(logits, num_experts=5, top_k=1)
        assert torch.allclose(weights, torch.ones_like(weights), **tolerance)

    def test_no_duplicate_experts_per_token(self):
        """Each token should be routed to top_k *distinct* experts."""
        logits = torch.randn(32, 8)
        _, indices = top_k_gating(logits, num_experts=8, top_k=4)
        for row in indices:
            assert len(row.unique()) == 4, "Duplicate expert selected for a token"


# ============================================================================
# load_balancing_loss
# ============================================================================


class TestLoadBalancingLoss:
    """Tests for the Switch-Transformer auxiliary load-balancing loss."""

    def test_returns_scalar(self):
        """Loss must be a scalar (0-dimensional) tensor."""
        logits = torch.randn(8, 4)
        _, indices = top_k_gating(logits, num_experts=4, top_k=2)
        loss = load_balancing_loss(logits, indices, num_experts=4)
        assert loss.shape == ()

    def test_non_negative(self):
        """Loss must be non-negative (product of non-negative terms)."""
        logits = torch.randn(16, 8)
        _, indices = top_k_gating(logits, num_experts=8, top_k=2)
        loss = load_balancing_loss(logits, indices, num_experts=8)
        assert loss.item() >= 0

    def test_differentiable_wrt_router_logits(self):
        """Gradient must flow back through router_logits."""
        logits = torch.randn(8, 4, requires_grad=True)
        _, indices = top_k_gating(logits.detach(), num_experts=4, top_k=2)
        loss = load_balancing_loss(logits, indices, num_experts=4)
        loss.backward()
        assert logits.grad is not None
        assert not torch.all(logits.grad == 0)

    def test_uniform_routing_lower_than_skewed(self):
        """Perfectly balanced routing should yield a lower loss than skewed routing.

        With perfectly uniform routing: f_i = P_i = 1/N for all i, so
        L_aux = N * sum(1/N * 1/N) = N * N/N^2 = 1.0.
        Skewed routing pushes f and P out of alignment, raising the loss.
        """
        num_experts = 4
        num_tokens = 100

        # Uniform logits → near-uniform softmax
        uniform_logits = torch.zeros(num_tokens, num_experts)
        _, uniform_indices = top_k_gating(
            uniform_logits, num_experts=num_experts, top_k=1
        )
        uniform_loss = load_balancing_loss(uniform_logits, uniform_indices, num_experts)

        # Very skewed logits → expert 0 receives almost all tokens
        skewed_logits = torch.full((num_tokens, num_experts), -1e6)
        skewed_logits[:, 0] = 1e6
        _, skewed_indices = top_k_gating(
            skewed_logits, num_experts=num_experts, top_k=1
        )
        skewed_loss = load_balancing_loss(skewed_logits, skewed_indices, num_experts)

        assert uniform_loss.item() < skewed_loss.item() + 1e-3

    def test_formula_value_uniform(self, tolerance):
        """With perfectly uniform softmax (equal logits, uniform dispatch):
        f_i = P_i = 1/N  =>  L_aux = N * sum_i(1/N * 1/N) = 1.0."""
        num_experts = 4
        num_tokens = 8
        logits = torch.zeros(num_tokens, num_experts)
        # Force perfectly uniform indices (each expert gets equal share)
        indices = torch.arange(num_tokens).unsqueeze(1) % num_experts
        loss = load_balancing_loss(logits, indices, num_experts)
        assert torch.allclose(loss, torch.tensor(1.0), **tolerance)


# ============================================================================
# ExpertFFN
# ============================================================================


class TestExpertFFN:
    """Tests for the single SwiGLU expert FFN."""

    def test_output_shape(self):
        """Output shape must match input shape."""
        expert = ExpertFFN(d_model=64, d_ff=256)
        x = torch.randn(4, 10, 64)
        out = expert(x)
        assert out.shape == x.shape

    def test_output_shape_2d(self):
        """Works on 2-D input (num_tokens, d_model)."""
        expert = ExpertFFN(d_model=32, d_ff=128)
        x = torch.randn(16, 32)
        out = expert(x)
        assert out.shape == x.shape

    def test_has_three_linear_layers(self):
        """ExpertFFN must contain exactly three Linear sub-modules."""
        expert = ExpertFFN(d_model=64, d_ff=256)
        linears = [m for m in expert.modules() if isinstance(m, torch.nn.Linear)]
        assert len(linears) == 3

    def test_no_bias(self):
        """All linear layers must have bias=None (bias-free)."""
        expert = ExpertFFN(d_model=64, d_ff=256)
        for m in expert.modules():
            if isinstance(m, torch.nn.Linear):
                assert m.bias is None, "ExpertFFN linear layers must have no bias"

    def test_linear_dimensions(self):
        """W1 and W_gate project d_model→d_ff; W2 projects d_ff→d_model."""
        expert = ExpertFFN(d_model=64, d_ff=256)
        linears = [m for m in expert.modules() if isinstance(m, torch.nn.Linear)]
        # Two up-projection layers (d_model -> d_ff)
        up_projs = [l for l in linears if l.in_features == 64 and l.out_features == 256]
        # One down-projection layer (d_ff -> d_model)
        down_projs = [l for l in linears if l.in_features == 256 and l.out_features == 64]
        assert len(up_projs) == 2
        assert len(down_projs) == 1

    def test_not_identity(self):
        """ExpertFFN output should not equal the input (non-trivial transform)."""
        expert = ExpertFFN(d_model=64, d_ff=256)
        x = torch.randn(4, 64)
        out = expert(x)
        assert not torch.allclose(out, x)

    def test_gradient_flows(self):
        """Gradients must propagate back through the expert."""
        expert = ExpertFFN(d_model=32, d_ff=128)
        x = torch.randn(4, 32, requires_grad=True)
        loss = expert(x).sum()
        loss.backward()
        assert x.grad is not None


# ============================================================================
# MoELayer
# ============================================================================


class TestMoELayer:
    """Tests for the full Mixture-of-Experts layer."""

    def test_returns_tuple(self):
        """forward() must return a (output, aux_loss) tuple."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=2)
        x = torch.randn(2, 5, 32)
        result = layer(x)
        assert isinstance(result, tuple) and len(result) == 2

    def test_output_shape_3d(self):
        """Output tensor must have the same shape as the input."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=2)
        x = torch.randn(2, 5, 32)
        out, _ = layer(x)
        assert out.shape == x.shape

    def test_output_shape_2d(self):
        """Also works with 2-D (num_tokens, d_model) input."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=1)
        x = torch.randn(10, 32)
        out, _ = layer(x)
        assert out.shape == x.shape

    def test_aux_loss_is_scalar(self):
        """Auxiliary loss must be a scalar."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=2)
        x = torch.randn(2, 5, 32)
        _, aux_loss = layer(x)
        assert aux_loss.shape == ()

    def test_aux_loss_non_negative(self):
        """Auxiliary loss must be non-negative."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=2)
        x = torch.randn(2, 5, 32)
        _, aux_loss = layer(x)
        assert aux_loss.item() >= 0

    def test_top_k_1(self):
        """MoELayer works correctly with top_k=1."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=1)
        x = torch.randn(2, 6, 32)
        out, aux_loss = layer(x)
        assert out.shape == x.shape
        assert aux_loss.shape == ()

    def test_top_k_equals_num_experts(self):
        """top_k == num_experts should work (dense routing)."""
        layer = MoELayer(d_model=16, d_ff=64, num_experts=3, top_k=3)
        x = torch.randn(2, 4, 16)
        out, _ = layer(x)
        assert out.shape == x.shape

    def test_assertion_top_k_exceeds_experts(self):
        """Constructing with top_k > num_experts must raise AssertionError."""
        with pytest.raises(AssertionError):
            MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=5)

    def test_has_router_and_experts(self):
        """MoELayer must have a 'router' Linear and an 'experts' ModuleList."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=2)
        assert hasattr(layer, "router")
        assert isinstance(layer.router, torch.nn.Linear)
        assert hasattr(layer, "experts")
        assert isinstance(layer.experts, torch.nn.ModuleList)
        assert len(layer.experts) == 4

    def test_router_shape(self):
        """Router must project d_model → num_experts."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=6, top_k=2)
        assert layer.router.in_features == 32
        assert layer.router.out_features == 6

    def test_gradient_flows_to_input(self):
        """Gradients must propagate back to the input tensor."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=2)
        x = torch.randn(2, 5, 32, requires_grad=True)
        out, aux_loss = layer(x)
        (out.sum() + aux_loss).backward()
        assert x.grad is not None

    def test_gradient_flows_to_router(self):
        """Gradients must reach the router weights (via aux_loss at least)."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=2)
        x = torch.randn(2, 5, 32)
        out, aux_loss = layer(x)
        (out.sum() + aux_loss).backward()
        assert layer.router.weight.grad is not None

    def test_output_not_all_zeros(self):
        """Output should not be a zero tensor for non-trivial input."""
        layer = MoELayer(d_model=32, d_ff=128, num_experts=4, top_k=2)
        x = torch.randn(2, 5, 32)
        out, _ = layer(x)
        assert not torch.all(out == 0)
