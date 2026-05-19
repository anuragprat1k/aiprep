"""
Tests for Exercise 29: Decoder-Only Transformer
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

_mod = _import_exercise("29_decoder_only_transformer")
CausalSelfAttention = _mod.CausalSelfAttention
SwiGLUFeedForward = _mod.SwiGLUFeedForward
TransformerBlock = _mod.TransformerBlock
DecoderOnlyTransformer = _mod.DecoderOnlyTransformer

D_MODEL = 64
NUM_HEADS = 4
MAX_SEQ = 128
BATCH = 2
SEQ = 16


# ============================================================================
# CausalSelfAttention
# ============================================================================


class TestCausalSelfAttention:
    """Tests for causal self-attention with RoPE."""

    def test_output_shape(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out = attn(x)
        assert out.shape == (BATCH, SEQ, D_MODEL)

    def test_has_four_linear_layers(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        linears = [m for m in attn.modules() if isinstance(m, nn.Linear)]
        assert len(linears) == 4

    def test_no_bias(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        for m in attn.modules():
            if isinstance(m, nn.Linear):
                assert m.bias is None

    def test_causal_masking(self):
        """First token's output must not change when later tokens change."""
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        attn.eval()
        x1 = torch.randn(1, SEQ, D_MODEL)
        x2 = x1.clone()
        x2[:, 1:, :] = torch.randn(1, SEQ - 1, D_MODEL)
        with torch.no_grad():
            out1 = attn(x1)
            out2 = attn(x2)
        assert torch.allclose(out1[:, 0, :], out2[:, 0, :], atol=1e-5)

    def test_has_rope_buffers(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        assert hasattr(attn, "cos") and hasattr(attn, "sin")
        assert attn.cos.shape == (MAX_SEQ, D_MODEL // NUM_HEADS)

    def test_has_mask_buffer(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        assert hasattr(attn, "mask")
        assert attn.mask.shape == (1, 1, MAX_SEQ, MAX_SEQ)

    def test_gradient_flows(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        x = torch.randn(BATCH, SEQ, D_MODEL, requires_grad=True)
        out = attn(x)
        out.sum().backward()
        assert x.grad is not None

    def test_different_seq_lengths(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        for s in [1, 8, 32]:
            out = attn(torch.randn(1, s, D_MODEL))
            assert out.shape == (1, s, D_MODEL)


# ============================================================================
# SwiGLUFeedForward
# ============================================================================


class TestSwiGLUFeedForward:
    """Tests for the SwiGLU feed-forward network."""

    def test_output_shape(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        assert ffn(x).shape == x.shape

    def test_output_shape_2d(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        x = torch.randn(16, D_MODEL)
        assert ffn(x).shape == x.shape

    def test_has_three_linear_layers(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        linears = [m for m in ffn.modules() if isinstance(m, nn.Linear)]
        assert len(linears) == 3

    def test_no_bias(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        for m in ffn.modules():
            if isinstance(m, nn.Linear):
                assert m.bias is None

    def test_custom_d_ff(self):
        ffn = SwiGLUFeedForward(D_MODEL, d_ff=256)
        linears = [m for m in ffn.modules() if isinstance(m, nn.Linear)]
        up_projs = [l for l in linears if l.out_features == 256]
        assert len(up_projs) == 2

    def test_auto_d_ff(self):
        """Auto d_ff should be ~8/3 * d_model, rounded to multiple of 64."""
        ffn = SwiGLUFeedForward(D_MODEL)
        linears = [m for m in ffn.modules() if isinstance(m, nn.Linear)]
        d_ff_vals = set()
        for l in linears:
            d_ff_vals.add(max(l.in_features, l.out_features))
        d_ff = max(d_ff_vals)
        assert d_ff % 64 == 0

    def test_gradient_flows(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        x = torch.randn(BATCH, SEQ, D_MODEL, requires_grad=True)
        ffn(x).sum().backward()
        assert x.grad is not None


# ============================================================================
# TransformerBlock
# ============================================================================


class TestTransformerBlock:
    """Tests for the pre-norm transformer block."""

    def test_output_shape(self):
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        assert block(x).shape == x.shape

    def test_has_two_norms(self):
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        norms = [m for m in block.modules() if isinstance(m, nn.RMSNorm)]
        assert len(norms) == 2

    def test_has_attention_and_ffn(self):
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        assert hasattr(block, "attn")
        assert hasattr(block, "ffn")

    def test_residual_connection(self):
        """With zero-initialized weights, output should approximate identity."""
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        # Zero out all linear weights
        for m in block.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out = block(x)
        assert torch.allclose(out, x, atol=1e-5)

    def test_gradient_flows(self):
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        x = torch.randn(BATCH, SEQ, D_MODEL, requires_grad=True)
        block(x).sum().backward()
        assert x.grad is not None


# ============================================================================
# DecoderOnlyTransformer
# ============================================================================


class TestDecoderOnlyTransformer:
    """Tests for the full decoder-only transformer."""

    VOCAB = 256
    N_LAYERS = 2

    def test_output_shape(self):
        model = DecoderOnlyTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, max_seq_len=MAX_SEQ
        )
        ids = torch.randint(0, self.VOCAB, (BATCH, SEQ))
        logits = model(ids)
        assert logits.shape == (BATCH, SEQ, self.VOCAB)

    def test_weight_tying(self):
        model = DecoderOnlyTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, max_seq_len=MAX_SEQ
        )
        assert model.lm_head.weight is model.embedding.weight

    def test_has_final_norm(self):
        model = DecoderOnlyTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, max_seq_len=MAX_SEQ
        )
        assert hasattr(model, "norm")
        assert isinstance(model.norm, nn.RMSNorm)

    def test_correct_num_layers(self):
        model = DecoderOnlyTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, max_seq_len=MAX_SEQ
        )
        assert len(model.layers) == self.N_LAYERS

    def test_no_positional_embedding(self):
        """Positions come from RoPE, not a separate embedding layer."""
        model = DecoderOnlyTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, max_seq_len=MAX_SEQ
        )
        embeddings = [m for m in model.modules() if isinstance(m, nn.Embedding)]
        assert len(embeddings) == 1  # only token embedding

    def test_gradient_flows(self):
        model = DecoderOnlyTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, max_seq_len=MAX_SEQ
        )
        ids = torch.randint(0, self.VOCAB, (BATCH, SEQ))
        logits = model(ids)
        logits.sum().backward()
        assert model.embedding.weight.grad is not None

    def test_causal_output(self):
        """Logits for token 0 must not change when later tokens change."""
        model = DecoderOnlyTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, max_seq_len=MAX_SEQ
        )
        model.eval()
        ids1 = torch.randint(0, self.VOCAB, (1, SEQ))
        ids2 = ids1.clone()
        ids2[:, 1:] = torch.randint(0, self.VOCAB, (1, SEQ - 1))
        with torch.no_grad():
            out1 = model(ids1)
            out2 = model(ids2)
        assert torch.allclose(out1[:, 0, :], out2[:, 0, :], atol=1e-5)
