"""
Exercise 29 (NumPy): Decoder-Only Transformer
==============================================

Pure-NumPy port of the GPT/LLaMA-style decoder-only transformer.

This is the dominant architecture for modern large language models (GPT-4,
LLaMA, Mistral, Gemma). Every token can only attend to itself and previous
tokens (causal masking), making it naturally suited for autoregressive
text generation.

No torch, no autograd. Use the tiny `np_nn` framework for Linear/Module so
structural tests (param counts, .modules(), .named_parameters()) still apply.
The token embedding is a plain parameter matrix of shape (vocab, d_model)
indexed by integer token ids.

Components you will implement:
    1. CausalSelfAttention  — multi-head attention with causal mask + RoPE
    2. SwiGLUFeedForward    — gated FFN used in LLaMA/Mistral
    3. TransformerBlock     — pre-norm residual block (attention + FFN)
    4. DecoderOnlyTransformer — full model: embeddings + N blocks + LM head

Reshape cheat-sheet:
    torch:  x.view(B, S, H, dk).transpose(1, 2)
    numpy:  x.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
    merge:  x.transpose(0, 2, 1, 3).reshape(B, S, H*dk)

Dependencies: numpy, exercises.np_nn
"""

import math
from typing import Optional

import numpy as np

from exercises.np_nn import Linear, Module, softmax


def _precompute_rope_frequencies(
    d_head: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute cosine and sine tables for Rotary Position Embeddings.

    PROVIDED — do NOT modify.

    NumPy port of the torch reference:
        freqs = 1.0 / (theta ** (arange(0, d_head, 2) / d_head))
        angles = outer(arange(max_seq_len), freqs)        # (S, d_head/2)
        cos = cos(angles) tiled twice along last axis      # (S, d_head)
        sin = sin(angles) tiled twice along last axis      # (S, d_head)

    Note torch's `.repeat(1, 2)` concatenates the table with itself, so
    in numpy use np.concatenate([t, t], axis=-1) (NOT np.repeat which
    interleaves).

    Args:
        d_head: Dimension per attention head (must be even).
        max_seq_len: Maximum sequence length to precompute for.
        theta: Base frequency (10000 in the original paper).

    Returns:
        cos: (max_seq_len, d_head) cosine of rotation angles
        sin: (max_seq_len, d_head) sine of rotation angles
    """
    freqs = 1.0 / (theta ** (np.arange(0, d_head, 2).astype(np.float64) / d_head))
    positions = np.arange(max_seq_len).astype(np.float64)
    angles = np.outer(positions, freqs)  # (seq_len, d_head/2)
    cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1)  # (S, d_head)
    sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1)  # (S, d_head)
    return cos, sin


def _apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply rotary position embeddings to a tensor.

    PROVIDED — do NOT modify.

    Args:
        x: (batch, num_heads, seq_len, d_head)
        cos: (seq_len, d_head) or broadcastable
        sin: (seq_len, d_head) or broadcastable

    Returns:
        Rotated tensor, same shape as x.
    """
    d_half = x.shape[-1] // 2
    x_rotated = np.concatenate([-x[..., d_half:], x[..., :d_half]], axis=-1)
    seq_len = x.shape[2]
    c = cos[:seq_len][None, None, :, :]  # (1, 1, seq, d_head)
    s = sin[:seq_len][None, None, :, :]
    return x * c + x_rotated * s


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Root Mean Square Layer Normalization (numpy).

    Matches torch.nn.RMSNorm with a learnable per-feature scale `weight`
    (initialised to ones) and default eps=1e-5:

        rms = sqrt(mean(x**2, axis=-1, keepdims=True) + eps)
        out = x / rms * weight

    Args:
        x: (..., d_model)
        weight: (d_model,) learnable scale
        eps: numerical stabiliser

    Returns:
        normalised tensor, same shape as x
    """
    raise NotImplementedError("Implement rms_norm")


class RMSNorm(Module):
    """Learnable RMSNorm module (weight parameter of shape (d_model,))."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        raise NotImplementedError("Implement RMSNorm.__init__")

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement RMSNorm.forward")


class CausalSelfAttention(Module):
    """Multi-head self-attention with causal masking and RoPE.

    Key differences from vanilla MHA:
        - Causal mask: each position can only attend to earlier positions
        - RoPE: positional information injected via rotation, not addition
        - Pre-norm: layer norm applied BEFORE attention (handled by the block)

    __init__:
        - assert d_model % num_heads == 0
        - W_q, W_k, W_v, W_o: Linear(d_model, d_model, bias=False)
        - precompute cos/sin via _precompute_rope_frequencies(d_head,
          max_seq_len) and store as plain numpy attrs (NOT parameters —
          assign to non-ndarray-tracked names is impossible since np_nn
          tracks every ndarray; store them as Python attributes via
          object.__setattr__ or wrap in a list/tuple to avoid registering
          them as trainable parameters).
        - causal mask = np.tril(np.ones((max_seq_len, max_seq_len))) reshaped
          to (1, 1, max_seq_len, max_seq_len); store the same way.

    forward(x): x is (B, S, d_model)
        1. project to Q, K, V; reshape to (B, num_heads, S, d_head)
        2. apply RoPE to Q and K
        3. scores = Q @ K^T / sqrt(d_head)
        4. mask future positions to -inf using the (sliced) causal mask
        5. softmax over last axis (use np_nn.softmax — stable)
        6. out = weights @ V; merge heads -> (B, S, d_model)
        7. apply W_o
    """

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 2048):
        super().__init__()
        raise NotImplementedError("Implement CausalSelfAttention.__init__")

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement CausalSelfAttention.forward")


class SwiGLUFeedForward(Module):
    """SwiGLU feed-forward network used in LLaMA, Mistral, etc.

        output = W_down( SiLU(W_gate(x)) * W_up(x) )

    where SiLU(x) = x * sigmoid(x).

    __init__:
        - if d_ff is None: d_ff = int(8/3 * d_model) rounded UP to the
          nearest multiple of 64.
        - W_gate: Linear(d_model, d_ff, bias=False)
        - W_up:   Linear(d_model, d_ff, bias=False)
        - W_down: Linear(d_ff, d_model, bias=False)

    forward(x): W_down( SiLU(W_gate(x)) * W_up(x) ), same shape as x.
    """

    def __init__(self, d_model: int, d_ff: Optional[int] = None):
        super().__init__()
        raise NotImplementedError("Implement SwiGLUFeedForward.__init__")

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement SwiGLUFeedForward.forward")


class TransformerBlock(Module):
    """Pre-norm transformer decoder block (GPT-2+/LLaMA/Mistral style):

        x = x + Attention(RMSNorm(x))
        x = x + FFN(RMSNorm(x))

    __init__:
        - attn_norm: RMSNorm(d_model)
        - attn: CausalSelfAttention(d_model, num_heads, max_seq_len)
        - ffn_norm: RMSNorm(d_model)
        - ffn: SwiGLUFeedForward(d_model, d_ff)
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: Optional[int] = None,
                 max_seq_len: int = 2048):
        super().__init__()
        raise NotImplementedError("Implement TransformerBlock.__init__")

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement TransformerBlock.forward")


class DecoderOnlyTransformer(Module):
    """Full decoder-only transformer language model.

    Architecture (following LLaMA/Mistral):
        1. Token embedding: parameter matrix (vocab_size, d_model),
           indexed by integer token ids -> (B, S, d_model)
        2. N x TransformerBlock
        3. Final RMSNorm
        4. LM head: logits = x @ embedding.T   (weight-tied with embedding;
           no separate parameter — the head reuses the embedding matrix)

    No positional embedding layer — positions are encoded via RoPE inside
    each attention layer.

    __init__:
        - self.embedding: register a parameter of shape (vocab_size, d_model)
          (e.g. np.random.randn(...) * (1/sqrt(d_model)) or normal(0,1));
          tests only check shape/tying/structure, not the init distribution.
        - self.layers: a Python list of num_layers TransformerBlock
          submodules. Register each as a submodule so .modules()/.parameters()
          recurse into them (e.g. self.layer_0 = ..., or register via
          named attributes / a small ModuleList helper).
        - self.norm: RMSNorm(d_model)
        - LM head is weight-tied: there is NO separate lm_head parameter;
          forward computes logits = x @ self.embedding.T

    forward(input_ids): (B, S) int ids -> logits (B, S, vocab_size)
        1. x = embedding[input_ids]
        2. pass through each block
        3. final RMSNorm
        4. logits = x @ embedding.T
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: Optional[int] = None,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        raise NotImplementedError("Implement DecoderOnlyTransformer.__init__")

    def forward(self, input_ids: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Implement DecoderOnlyTransformer.forward")
