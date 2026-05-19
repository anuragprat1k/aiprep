"""
Tests for NumPy Exercise 29: Decoder-Only Transformer

Self-contained: verifies properties + a pure-NumPy reference. No torch.

Autograd-flow tests are replaced with finite-difference input-sensitivity
checks (NumPy has no autograd, but a correct forward must be input-sensitive
and finite). The causal-masking tests stay as exact-equality checks: that
property is the load-bearing correctness guarantee of a decoder.

Structural notes for the numpy port:
    - nn.Linear        -> exercises.np_nn.Linear
    - nn.RMSNorm       -> exercise's RMSNorm module
    - nn.Embedding     -> a parameter matrix (vocab, d_model); the model
                          exposes it as `.embedding` (an np.ndarray) and the
                          LM head is weight-tied (logits = x @ embedding.T,
                          no separate lm_head parameter).
"""

import math
import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from exercises.np_nn import Linear
from tests_np.conftest import _import_exercise_np

_mod = _import_exercise_np("29_decoder_only_transformer")
CausalSelfAttention = _mod.CausalSelfAttention
SwiGLUFeedForward = _mod.SwiGLUFeedForward
TransformerBlock = _mod.TransformerBlock
DecoderOnlyTransformer = _mod.DecoderOnlyTransformer
RMSNorm = _mod.RMSNorm

D_MODEL = 64
NUM_HEADS = 4
MAX_SEQ = 128
BATCH = 2
SEQ = 16


def _finite_and_sensitive(fn, x):
    """Output is finite and a small input perturbation changes it."""
    y0 = fn(x)
    assert np.all(np.isfinite(y0))
    xp = x.copy()
    xp.flat[0] += 1e-4
    y1 = fn(xp)
    assert np.all(np.isfinite(y1))
    assert not np.allclose(y0, y1), "output insensitive to input — broken forward"


# ============================================================================
# CausalSelfAttention
# ============================================================================


class TestCausalSelfAttention:
    """Tests for causal self-attention with RoPE."""

    def test_output_shape(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        assert attn(x).shape == (BATCH, SEQ, D_MODEL)

    def test_has_four_linear_layers(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        linears = [m for m in attn.modules() if isinstance(m, Linear)]
        assert len(linears) == 4

    def test_no_bias(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        for m in attn.modules():
            if isinstance(m, Linear):
                assert m.bias is None

    def test_causal_masking(self):
        """First token's output must not change when later tokens change."""
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        attn.eval()
        x1 = np.random.randn(1, SEQ, D_MODEL)
        x2 = x1.copy()
        x2[:, 1:, :] = np.random.randn(1, SEQ - 1, D_MODEL)
        out1 = attn(x1)
        out2 = attn(x2)
        assert np.allclose(out1[:, 0, :], out2[:, 0, :], atol=1e-5)

    def test_has_rope_buffers(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        assert hasattr(attn, "cos") and hasattr(attn, "sin")
        assert attn.cos.shape == (MAX_SEQ, D_MODEL // NUM_HEADS)

    def test_rope_buffers_not_parameters(self):
        """cos/sin/mask are buffers, not trainable parameters."""
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        names = {n for n, _ in attn.named_parameters()}
        assert not any(b in names for b in ("cos", "sin", "mask"))

    def test_has_mask_buffer(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        assert hasattr(attn, "mask")
        assert attn.mask.shape == (1, 1, MAX_SEQ, MAX_SEQ)

    def test_input_sensitivity(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        _finite_and_sensitive(attn, x)

    def test_different_seq_lengths(self):
        attn = CausalSelfAttention(D_MODEL, NUM_HEADS, MAX_SEQ)
        for s in [1, 8, 32]:
            out = attn(np.random.randn(1, s, D_MODEL))
            assert out.shape == (1, s, D_MODEL)

    def test_d_model_divisibility_assertion(self):
        with pytest.raises((AssertionError, ValueError)):
            CausalSelfAttention(65, NUM_HEADS, MAX_SEQ)


# ============================================================================
# SwiGLUFeedForward
# ============================================================================


class TestSwiGLUFeedForward:
    """Tests for the SwiGLU feed-forward network."""

    def test_output_shape(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        assert ffn(x).shape == x.shape

    def test_output_shape_2d(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        x = np.random.randn(16, D_MODEL)
        assert ffn(x).shape == x.shape

    def test_has_three_linear_layers(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        linears = [m for m in ffn.modules() if isinstance(m, Linear)]
        assert len(linears) == 3

    def test_no_bias(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        for m in ffn.modules():
            if isinstance(m, Linear):
                assert m.bias is None

    def test_custom_d_ff(self):
        ffn = SwiGLUFeedForward(D_MODEL, d_ff=256)
        linears = [m for m in ffn.modules() if isinstance(m, Linear)]
        up_projs = [l for l in linears if l.out_features == 256]
        assert len(up_projs) == 2

    def test_auto_d_ff(self):
        """Auto d_ff should be ~8/3 * d_model, rounded to multiple of 64."""
        ffn = SwiGLUFeedForward(D_MODEL)
        linears = [m for m in ffn.modules() if isinstance(m, Linear)]
        d_ff = max(max(l.in_features, l.out_features) for l in linears)
        assert d_ff % 64 == 0

    def test_silu_gating_reference(self):
        """Forward matches W_down(SiLU(W_gate x) * W_up x)."""
        ffn = SwiGLUFeedForward(D_MODEL, d_ff=128)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        g = ffn.W_gate(x)
        silu = g * (1.0 / (1.0 + np.exp(-g)))
        ref = ffn.W_down(silu * ffn.W_up(x))
        assert np.allclose(ffn(x), ref, atol=1e-6)

    def test_input_sensitivity(self):
        ffn = SwiGLUFeedForward(D_MODEL)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        _finite_and_sensitive(ffn, x)


# ============================================================================
# TransformerBlock
# ============================================================================


class TestTransformerBlock:
    """Tests for the pre-norm transformer block."""

    def test_output_shape(self):
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        assert block(x).shape == x.shape

    def test_has_two_norms(self):
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        norms = [m for m in block.modules() if isinstance(m, RMSNorm)]
        assert len(norms) == 2

    def test_has_attention_and_ffn(self):
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        assert hasattr(block, "attn")
        assert hasattr(block, "ffn")

    def test_residual_connection(self):
        """With zero-initialized linear weights, the block is the identity."""
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        for m in block.modules():
            if isinstance(m, Linear):
                m.weight = np.zeros_like(m.weight)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        assert np.allclose(block(x), x, atol=1e-5)

    def test_pre_norm_ordering(self):
        """Pre-norm: x + attn(norm(x)) + ffn(norm(...)). Verify residual
        path by zeroing only the FFN so block == x + attn(attn_norm(x))."""
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        for m in block.ffn.modules():
            if isinstance(m, Linear):
                m.weight = np.zeros_like(m.weight)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        expected = x + block.attn(block.attn_norm(x))
        assert np.allclose(block(x), expected, atol=1e-6)

    def test_input_sensitivity(self):
        block = TransformerBlock(D_MODEL, NUM_HEADS, max_seq_len=MAX_SEQ)
        x = np.random.randn(BATCH, SEQ, D_MODEL)
        _finite_and_sensitive(block, x)


# ============================================================================
# DecoderOnlyTransformer
# ============================================================================


class TestDecoderOnlyTransformer:
    """Tests for the full decoder-only transformer."""

    VOCAB = 256
    N_LAYERS = 2

    def _model(self):
        return DecoderOnlyTransformer(
            self.VOCAB, D_MODEL, NUM_HEADS, self.N_LAYERS, max_seq_len=MAX_SEQ
        )

    def test_output_shape(self):
        model = self._model()
        ids = np.random.randint(0, self.VOCAB, (BATCH, SEQ))
        logits = model(ids)
        assert logits.shape == (BATCH, SEQ, self.VOCAB)

    def test_weight_tying(self):
        """LM head must share storage with the token embedding matrix."""
        model = self._model()
        ids = np.random.randint(0, self.VOCAB, (1, SEQ))
        logits = model(ids)
        # Reference LM head from the (tied) embedding matrix.
        emb = model.embedding
        # Recompute hidden states up to the final norm, then project.
        x = emb[ids]
        for layer in model.layers:
            x = layer(x)
        x = model.norm(x)
        assert np.allclose(logits, x @ emb.T, atol=1e-6)
        # No separate lm_head parameter exists.
        names = {n for n, _ in model.named_parameters()}
        assert not any("lm_head" in n for n in names)

    def test_has_final_norm(self):
        model = self._model()
        assert hasattr(model, "norm")
        assert isinstance(model.norm, RMSNorm)

    def test_correct_num_layers(self):
        model = self._model()
        assert len(model.layers) == self.N_LAYERS

    def test_no_positional_embedding(self):
        """Positions come from RoPE; only the token embedding matrix exists."""
        model = self._model()
        emb_params = [n for n, _ in model.named_parameters()
                      if n.split(".")[-1] == "embedding"]
        assert len(emb_params) == 1
        assert model.embedding.shape == (self.VOCAB, D_MODEL)

    def test_input_sensitivity(self):
        """Logits change when an input token id changes (no autograd)."""
        model = self._model()
        ids = np.random.randint(0, self.VOCAB, (BATCH, SEQ))
        out0 = model(ids)
        assert np.all(np.isfinite(out0))
        ids2 = ids.copy()
        ids2[0, -1] = (ids2[0, -1] + 1) % self.VOCAB
        out1 = model(ids2)
        assert np.all(np.isfinite(out1))
        assert not np.allclose(out0, out1)

    def test_causal_output(self):
        """Logits for token 0 must not change when later tokens change."""
        model = self._model()
        model.eval()
        ids1 = np.random.randint(0, self.VOCAB, (1, SEQ))
        ids2 = ids1.copy()
        ids2[:, 1:] = np.random.randint(0, self.VOCAB, (1, SEQ - 1))
        out1 = model(ids1)
        out2 = model(ids2)
        assert np.allclose(out1[:, 0, :], out2[:, 0, :], atol=1e-5)

    def test_no_nan_inf(self):
        model = self._model()
        ids = np.random.randint(0, self.VOCAB, (BATCH, SEQ))
        logits = model(ids)
        assert np.all(np.isfinite(logits))
