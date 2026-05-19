"""
Tests for Exercise 31: Hybrid Mamba-Transformer (Nemotron-3 Style)
"""

import os
import sys

import pytest
import torch
import torch.nn as nn

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("31_hybrid_mamba_transformer")
SelectiveSSM = _mod.SelectiveSSM
MambaBlock = _mod.MambaBlock
HybridMambaTransformer = _mod.HybridMambaTransformer

D_MODEL = 64
D_INNER = 128
D_STATE = 16
NUM_HEADS = 4
MAX_SEQ = 128
BATCH = 2
SEQ = 16


# ============================================================================
# SelectiveSSM
# ============================================================================


class TestSelectiveSSM:
    """Tests for the selective state space model."""

    def test_output_shape(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        x = torch.randn(BATCH, SEQ, D_INNER)
        out = ssm(x)
        assert out.shape == (BATCH, SEQ, D_INNER)

    def test_has_a_log_parameter(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        assert hasattr(ssm, "A_log")
        assert isinstance(ssm.A_log, nn.Parameter)
        assert ssm.A_log.shape == (D_INNER, D_STATE)

    def test_has_projections(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        assert hasattr(ssm, "B_proj")
        assert hasattr(ssm, "C_proj")
        assert hasattr(ssm, "dt_proj")

    def test_b_proj_shape(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        assert ssm.B_proj.in_features == D_INNER
        assert ssm.B_proj.out_features == D_STATE

    def test_c_proj_shape(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        assert ssm.C_proj.in_features == D_INNER
        assert ssm.C_proj.out_features == D_STATE

    def test_dt_proj_shape(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        assert ssm.dt_proj.in_features == D_INNER
        assert ssm.dt_proj.out_features == D_INNER

    def test_gradient_flows(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        x = torch.randn(BATCH, SEQ, D_INNER, requires_grad=True)
        out = ssm(x)
        out.sum().backward()
        assert x.grad is not None
        assert ssm.A_log.grad is not None

    def test_different_seq_lengths(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        for s in [1, 8, 32]:
            out = ssm(torch.randn(1, s, D_INNER))
            assert out.shape == (1, s, D_INNER)

    def test_output_not_zeros(self):
        ssm = SelectiveSSM(D_INNER, D_STATE)
        x = torch.randn(BATCH, SEQ, D_INNER)
        out = ssm(x)
        assert not torch.all(out == 0)

    def test_causal_property(self):
        """Output at time t should depend only on inputs at times [0..t]."""
        ssm = SelectiveSSM(D_INNER, D_STATE)
        ssm.eval()
        x1 = torch.randn(1, SEQ, D_INNER)
        x2 = x1.clone()
        x2[:, SEQ // 2:, :] = torch.randn(1, SEQ - SEQ // 2, D_INNER)
        with torch.no_grad():
            out1 = ssm(x1)
            out2 = ssm(x2)
        # Outputs should match up to the point of divergence
        assert torch.allclose(out1[:, :SEQ // 2, :], out2[:, :SEQ // 2, :], atol=1e-5)


# ============================================================================
# MambaBlock
# ============================================================================


class TestMambaBlock:
    """Tests for the full Mamba block."""

    def test_output_shape(self):
        block = MambaBlock(D_MODEL, d_state=D_STATE)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out = block(x)
        assert out.shape == (BATCH, SEQ, D_MODEL)

    def test_has_in_proj(self):
        block = MambaBlock(D_MODEL, d_inner=D_INNER, d_state=D_STATE)
        assert hasattr(block, "in_proj")
        assert block.in_proj.in_features == D_MODEL
        assert block.in_proj.out_features == 2 * D_INNER

    def test_has_conv1d(self):
        block = MambaBlock(D_MODEL, d_inner=D_INNER, d_state=D_STATE)
        assert hasattr(block, "conv1d")
        assert isinstance(block.conv1d, nn.Conv1d)
        assert block.conv1d.groups == D_INNER  # depthwise

    def test_has_ssm(self):
        block = MambaBlock(D_MODEL, d_inner=D_INNER, d_state=D_STATE)
        assert hasattr(block, "ssm")

    def test_has_out_proj(self):
        block = MambaBlock(D_MODEL, d_inner=D_INNER, d_state=D_STATE)
        assert hasattr(block, "out_proj")
        assert block.out_proj.in_features == D_INNER
        assert block.out_proj.out_features == D_MODEL

    def test_has_norm(self):
        block = MambaBlock(D_MODEL, d_state=D_STATE)
        assert hasattr(block, "norm")
        assert isinstance(block.norm, nn.RMSNorm)

    def test_residual_connection(self):
        """With zero-initialized weights, output should approximate identity."""
        block = MambaBlock(D_MODEL, d_state=D_STATE)
        for m in block.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.zeros_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out = block(x)
        assert torch.allclose(out, x, atol=1e-5)

    def test_gradient_flows(self):
        block = MambaBlock(D_MODEL, d_state=D_STATE)
        x = torch.randn(BATCH, SEQ, D_MODEL, requires_grad=True)
        out = block(x)
        out.sum().backward()
        assert x.grad is not None

    def test_default_d_inner(self):
        """Default d_inner should be 2 * d_model."""
        block = MambaBlock(D_MODEL, d_state=D_STATE)
        assert block.in_proj.out_features == 2 * (2 * D_MODEL)

    def test_different_seq_lengths(self):
        block = MambaBlock(D_MODEL, d_state=D_STATE)
        for s in [1, 8, 32]:
            out = block(torch.randn(1, s, D_MODEL))
            assert out.shape == (1, s, D_MODEL)


# ============================================================================
# HybridMambaTransformer
# ============================================================================


class TestHybridMambaTransformer:
    """Tests for the hybrid Mamba-Transformer model."""

    VOCAB = 256
    N_LAYERS = 8
    ATTN_PERIOD = 4

    def test_output_shape(self):
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS,
            d_state=D_STATE, attn_period=self.ATTN_PERIOD, max_seq_len=MAX_SEQ,
        )
        ids = torch.randint(0, self.VOCAB, (BATCH, SEQ))
        logits = model(ids)
        assert logits.shape == (BATCH, SEQ, self.VOCAB)

    def test_weight_tying(self):
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS,
            d_state=D_STATE, attn_period=self.ATTN_PERIOD, max_seq_len=MAX_SEQ,
        )
        assert model.lm_head.weight is model.embedding.weight

    def test_correct_num_layers(self):
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS,
            d_state=D_STATE, attn_period=self.ATTN_PERIOD, max_seq_len=MAX_SEQ,
        )
        assert len(model.layers) == self.N_LAYERS

    def test_layer_pattern(self):
        """Verify the correct alternation of Mamba and attention blocks."""
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS,
            d_state=D_STATE, attn_period=self.ATTN_PERIOD, max_seq_len=MAX_SEQ,
        )
        # With attn_period=4: layers 3,7 (0-indexed) should be attention
        for i, layer in enumerate(model.layers):
            if (i + 1) % self.ATTN_PERIOD == 0:
                # Should be an attention block — check it has W_q or similar
                has_attn = any(
                    hasattr(m, "W_q") for m in layer.modules()
                )
                assert has_attn, f"Layer {i} should be attention but isn't"
            else:
                # Should be a Mamba block — check it has ssm
                has_ssm = any(
                    hasattr(m, "A_log") for m in layer.modules()
                )
                assert has_ssm, f"Layer {i} should be Mamba but isn't"

    def test_num_attention_layers(self):
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS,
            d_state=D_STATE, attn_period=self.ATTN_PERIOD, max_seq_len=MAX_SEQ,
        )
        attn_count = sum(
            1 for i in range(self.N_LAYERS)
            if (i + 1) % self.ATTN_PERIOD == 0
        )
        # Count layers that have attention (W_q)
        actual_attn = sum(
            1 for layer in model.layers
            if any(hasattr(m, "W_q") for m in layer.modules())
        )
        assert actual_attn == attn_count

    def test_has_final_norm(self):
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS,
            d_state=D_STATE, attn_period=self.ATTN_PERIOD, max_seq_len=MAX_SEQ,
        )
        assert hasattr(model, "norm")
        assert isinstance(model.norm, nn.RMSNorm)

    def test_single_embedding(self):
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS,
            d_state=D_STATE, attn_period=self.ATTN_PERIOD, max_seq_len=MAX_SEQ,
        )
        embeddings = [m for m in model.modules() if isinstance(m, nn.Embedding)]
        assert len(embeddings) == 1

    def test_gradient_flows(self):
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS,
            d_state=D_STATE, attn_period=self.ATTN_PERIOD, max_seq_len=MAX_SEQ,
        )
        ids = torch.randint(0, self.VOCAB, (BATCH, SEQ))
        logits = model(ids)
        logits.sum().backward()
        assert model.embedding.weight.grad is not None

    def test_all_mamba_config(self):
        """With attn_period > num_layers, all layers should be Mamba."""
        model = HybridMambaTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, 4,
            d_state=D_STATE, attn_period=100, max_seq_len=MAX_SEQ,
        )
        attn_layers = sum(
            1 for layer in model.layers
            if any(hasattr(m, "W_q") for m in layer.modules())
        )
        assert attn_layers == 0
