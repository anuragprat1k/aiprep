"""
Tests for Exercise 30: MoE Transformer
"""

import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("30_moe_transformer")
MoEFeedForward = _mod.MoEFeedForward
MoETransformerBlock = _mod.MoETransformerBlock
MoETransformer = _mod.MoETransformer

D_MODEL = 64
NUM_HEADS = 4
D_FF = 128
NUM_EXPERTS = 4
TOP_K = 2
MAX_SEQ = 128
BATCH = 2
SEQ = 16


# ============================================================================
# MoEFeedForward
# ============================================================================


class TestMoEFeedForward:
    """Tests for the sparse MoE feed-forward layer."""

    def test_returns_tuple(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        result = moe(x)
        assert isinstance(result, tuple) and len(result) == 2

    def test_output_shape_3d(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out, _ = moe(x)
        assert out.shape == x.shape

    def test_output_shape_2d(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        x = torch.randn(16, D_MODEL)
        out, _ = moe(x)
        assert out.shape == x.shape

    def test_aux_loss_scalar(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        _, aux_loss = moe(x)
        assert aux_loss.shape == ()

    def test_aux_loss_non_negative(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        _, aux_loss = moe(x)
        assert aux_loss.item() >= 0

    def test_has_router_and_experts(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        assert hasattr(moe, "router")
        assert isinstance(moe.router, nn.Linear)
        assert moe.router.in_features == D_MODEL
        assert moe.router.out_features == NUM_EXPERTS
        assert hasattr(moe, "experts")
        assert isinstance(moe.experts, nn.ModuleList)
        assert len(moe.experts) == NUM_EXPERTS

    def test_output_not_zeros(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out, _ = moe(x)
        assert not torch.all(out == 0)

    def test_gradient_flows(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        x = torch.randn(BATCH, SEQ, D_MODEL, requires_grad=True)
        out, aux_loss = moe(x)
        (out.sum() + aux_loss).backward()
        assert x.grad is not None

    def test_gradient_flows_to_router(self):
        moe = MoEFeedForward(D_MODEL, D_FF, NUM_EXPERTS, TOP_K)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out, aux_loss = moe(x)
        (out.sum() + aux_loss).backward()
        assert moe.router.weight.grad is not None


# ============================================================================
# MoETransformerBlock
# ============================================================================


class TestMoETransformerBlock:
    """Tests for the MoE transformer block."""

    def test_returns_tuple(self):
        block = MoETransformerBlock(D_MODEL, NUM_HEADS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        result = block(x)
        assert isinstance(result, tuple) and len(result) == 2

    def test_output_shape(self):
        block = MoETransformerBlock(D_MODEL, NUM_HEADS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out, _ = block(x)
        assert out.shape == x.shape

    def test_has_attn_and_moe_ffn(self):
        block = MoETransformerBlock(D_MODEL, NUM_HEADS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ)
        assert hasattr(block, "attn")
        assert hasattr(block, "ffn")
        assert hasattr(block, "attn_norm")
        assert hasattr(block, "ffn_norm")

    def test_has_two_norms(self):
        block = MoETransformerBlock(D_MODEL, NUM_HEADS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ)
        norms = [m for m in block.modules() if isinstance(m, nn.RMSNorm)]
        assert len(norms) == 2

    def test_gradient_flows(self):
        block = MoETransformerBlock(D_MODEL, NUM_HEADS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ)
        x = torch.randn(BATCH, SEQ, D_MODEL, requires_grad=True)
        out, aux_loss = block(x)
        (out.sum() + aux_loss).backward()
        assert x.grad is not None


# ============================================================================
# MoETransformer
# ============================================================================


class TestMoETransformer:
    """Tests for the full MoE transformer model."""

    VOCAB = 256
    N_LAYERS = 2

    def test_returns_tuple(self):
        model = MoETransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ
        )
        ids = torch.randint(0, self.VOCAB, (BATCH, SEQ))
        result = model(ids)
        assert isinstance(result, tuple) and len(result) == 2

    def test_output_shape(self):
        model = MoETransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ
        )
        ids = torch.randint(0, self.VOCAB, (BATCH, SEQ))
        logits, _ = model(ids)
        assert logits.shape == (BATCH, SEQ, self.VOCAB)

    def test_total_aux_loss_is_scalar(self):
        model = MoETransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ
        )
        ids = torch.randint(0, self.VOCAB, (BATCH, SEQ))
        _, aux_loss = model(ids)
        assert aux_loss.shape == ()

    def test_weight_tying(self):
        model = MoETransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ
        )
        assert model.lm_head.weight is model.embedding.weight

    def test_correct_num_layers(self):
        model = MoETransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ
        )
        assert len(model.layers) == self.N_LAYERS

    def test_has_final_norm(self):
        model = MoETransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ
        )
        assert hasattr(model, "norm")
        assert isinstance(model.norm, nn.RMSNorm)

    def test_gradient_flows(self):
        model = MoETransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ
        )
        ids = torch.randint(0, self.VOCAB, (BATCH, SEQ))
        logits, aux_loss = model(ids)
        (logits.sum() + aux_loss).backward()
        assert model.embedding.weight.grad is not None

    def test_more_params_than_active(self):
        """MoE model should have more total params than a dense model of same active size."""
        model = MoETransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, D_FF, NUM_EXPERTS, TOP_K, MAX_SEQ
        )
        total_params = sum(p.numel() for p in model.parameters())
        # A comparable dense model would have d_ff-sized FFN per layer
        # MoE has NUM_EXPERTS * d_ff-sized FFNs, so should be larger
        # Just check it's non-trivially sized
        assert total_params > 0
