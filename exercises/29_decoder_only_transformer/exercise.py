"""
Exercise 29: Decoder-Only Transformer
======================================

Build a GPT/LLaMA-style decoder-only transformer from scratch.

This is the dominant architecture for modern large language models (GPT-4,
LLaMA, Mistral, Gemma). Every token can only attend to itself and previous
tokens (causal masking), making it naturally suited for autoregressive
text generation.

Architectural strengths:
    - Simple and elegant: one stack of identical blocks
    - Naturally autoregressive: causal masking means no information leakage
    - Scales predictably with compute (Chinchilla scaling laws)
    - Unified architecture for both training and inference
    - KV caching makes incremental generation efficient

Components you will implement:
    1. CausalSelfAttention  — multi-head attention with causal mask + RoPE
    2. SwiGLUFeedForward    — gated FFN used in LLaMA/Mistral
    3. TransformerBlock      — pre-norm residual block (attention + FFN)
    4. DecoderOnlyTransformer — full model: embeddings + N blocks + LM head

Dependencies: torch
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def _precompute_rope_frequencies(
    d_head: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Position Embeddings.

    PROVIDED — do NOT modify.

    RoPE encodes position by rotating pairs of dimensions in the query/key
    vectors. This function precomputes the rotation angles.

    Args:
        d_head: Dimension per attention head (must be even).
        max_seq_len: Maximum sequence length to precompute for.
        theta: Base frequency (10000 in the original paper).

    Returns:
        cos: (max_seq_len, d_head) cosine of rotation angles
        sin: (max_seq_len, d_head) sine of rotation angles
    """
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)  # (seq_len, d_head/2)
    cos = torch.cos(angles).repeat(1, 2)  # (seq_len, d_head)
    sin = torch.sin(angles).repeat(1, 2)  # (seq_len, d_head)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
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
    x_rotated = torch.cat([-x[..., d_half:], x[..., :d_half]], dim=-1)
    cos = cos[:x.shape[2]].unsqueeze(0).unsqueeze(0)  # (1, 1, seq, d_head)
    sin = sin[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    return x * cos + x_rotated * sin


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with causal masking and RoPE.

    This is the attention layer used in modern decoder-only transformers.
    Key differences from vanilla MHA:
        - Causal mask: each position can only attend to earlier positions
        - RoPE: positional information injected via rotation, not addition
        - Pre-norm: layer norm is applied BEFORE attention (handled by the block)

    Architecture:
        1. Project input to Q, K, V via separate linear layers (no bias)
        2. Reshape to (batch, num_heads, seq_len, d_head)
        3. Apply RoPE to Q and K
        4. Compute scaled dot-product attention with causal mask
        5. Concatenate heads and project output

    The causal mask is a lower-triangular matrix: position i can attend to
    positions [0, 1, ..., i] but not to positions [i+1, ...].
    """

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 2048):
        """Initialize causal self-attention.

        Create three bias-free linear projections (W_q, W_k, W_v) and one
        output projection (W_o, also bias-free).

        Precompute RoPE frequencies using _precompute_rope_frequencies and
        register them as buffers (not parameters) so they move with the model
        to different devices but are not trained.

        Register the causal mask as a buffer:
            mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
            reshaped to (1, 1, max_seq_len, max_seq_len) for broadcasting.

        Args:
            d_model: Model dimension. Must be divisible by num_heads.
            num_heads: Number of attention heads.
            max_seq_len: Maximum sequence length for RoPE and causal mask.
        """
        raise NotImplementedError("Implement CausalSelfAttention.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of causal self-attention.

        Steps:
            1. Project to Q, K, V: each (batch, seq_len, d_model)
            2. Reshape each to (batch, num_heads, seq_len, d_head)
               Hint: view(B, S, num_heads, d_head).transpose(1, 2)
            3. Apply RoPE to Q and K using _apply_rope with the registered
               cos and sin buffers
            4. Compute attention scores: Q @ K^T / sqrt(d_head)
            5. Apply causal mask: set future positions to -inf
               Use the registered mask buffer, sliced to [:, :, :S, :S]
               Set positions where mask == 0 to float('-inf')
            6. Softmax over the last dimension
            7. Compute output: attention_weights @ V
            8. Reshape back: (batch, seq_len, d_model)
            9. Apply output projection

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        raise NotImplementedError("Implement CausalSelfAttention.forward")


class SwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward network used in LLaMA, Mistral, etc.

    The SwiGLU FFN replaces the standard ReLU FFN with a gated architecture:
        output = W_down( SiLU(W_gate(x)) * W_up(x) )

    Compared to standard FFN (W2(ReLU(W1(x)))):
        - The gating mechanism (SiLU branch * value branch) is more expressive
        - SiLU (x * sigmoid(x)) is smoother than ReLU, aiding optimization
        - d_ff is typically set to (8/3) * d_model (rounded to a multiple of 256)
          to keep parameter count similar to a standard 4x FFN

    All linear layers are bias-free (standard in modern LLMs).
    """

    def __init__(self, d_model: int, d_ff: Optional[int] = None):
        """Initialize SwiGLU feed-forward network.

        Create three bias-free linear layers:
            W_gate: d_model -> d_ff   (gate projection, fed through SiLU)
            W_up:   d_model -> d_ff   (value projection)
            W_down: d_ff -> d_model   (down projection)

        If d_ff is not provided, compute it as: int(8/3 * d_model) rounded
        up to the nearest multiple of 64 for hardware efficiency.

        Args:
            d_model: Model dimension.
            d_ff: Intermediate dimension. If None, auto-computed.
        """
        raise NotImplementedError("Implement SwiGLUFeedForward.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: W_down( SiLU(W_gate(x)) * W_up(x) )

        Args:
            x: (batch, seq_len, d_model) or (*, d_model)

        Returns:
            output: same shape as x
        """
        raise NotImplementedError("Implement SwiGLUFeedForward.forward")


class TransformerBlock(nn.Module):
    """Pre-norm transformer decoder block.

    Modern LLMs (GPT-2+, LLaMA, Mistral) use pre-norm residual connections:
        x = x + Attention(RMSNorm(x))
        x = x + FFN(RMSNorm(x))

    This is more stable than post-norm (original Transformer) because the
    residual stream stays close to the identity function, preventing
    gradient explosion in deep networks.

    We use nn.RMSNorm (Root Mean Square Layer Normalization) which is
    slightly faster than LayerNorm and used in LLaMA/Mistral.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: Optional[int] = None,
                 max_seq_len: int = 2048):
        """Initialize a transformer block.

        Create:
            - attn_norm: nn.RMSNorm(d_model) — norm before attention
            - attn: CausalSelfAttention(d_model, num_heads, max_seq_len)
            - ffn_norm: nn.RMSNorm(d_model) — norm before FFN
            - ffn: SwiGLUFeedForward(d_model, d_ff)

        Args:
            d_model: Model dimension.
            num_heads: Number of attention heads.
            d_ff: FFN intermediate dimension (None = auto).
            max_seq_len: Maximum sequence length.
        """
        raise NotImplementedError("Implement TransformerBlock.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with pre-norm residual connections.

        Compute:
            x = x + self.attn(self.attn_norm(x))
            x = x + self.ffn(self.ffn_norm(x))

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        raise NotImplementedError("Implement TransformerBlock.forward")


class DecoderOnlyTransformer(nn.Module):
    """Full decoder-only transformer language model.

    Architecture (following LLaMA/Mistral):
        1. Token embedding: nn.Embedding(vocab_size, d_model)
        2. N x TransformerBlock
        3. Final RMSNorm
        4. Language model head: Linear(d_model, vocab_size, bias=False)

    Weight tying: The LM head shares weights with the token embedding
    (self.lm_head.weight = self.embedding.weight). This reduces parameter
    count and acts as a regularizer.

    No positional embedding layer — positions are encoded via RoPE inside
    each attention layer.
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
        """Initialize the decoder-only transformer.

        Create:
            - embedding: nn.Embedding(vocab_size, d_model)
            - layers: nn.ModuleList of num_layers TransformerBlocks
            - norm: nn.RMSNorm(d_model) — final norm
            - lm_head: nn.Linear(d_model, vocab_size, bias=False)

        After creation, tie weights: self.lm_head.weight = self.embedding.weight

        Args:
            vocab_size: Vocabulary size.
            d_model: Model dimension.
            num_heads: Number of attention heads per layer.
            num_layers: Number of transformer blocks.
            d_ff: FFN intermediate dimension (None = auto).
            max_seq_len: Maximum sequence length.
        """
        raise NotImplementedError("Implement DecoderOnlyTransformer.__init__")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass: tokens in, logits out.

        Steps:
            1. Embed tokens: x = self.embedding(input_ids)
            2. Pass through each transformer block sequentially
            3. Apply final norm
            4. Project to vocabulary logits via lm_head

        Args:
            input_ids: (batch, seq_len) integer token IDs

        Returns:
            logits: (batch, seq_len, vocab_size) — raw unnormalized scores
        """
        raise NotImplementedError("Implement DecoderOnlyTransformer.forward")
