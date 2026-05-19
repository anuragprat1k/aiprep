"""
Exercise 31: Hybrid Mamba-Transformer (Nemotron-3 Style)
========================================================

Build a hybrid architecture that alternates Mamba (selective SSM) layers
with standard transformer attention layers, following the design used in
NVIDIA's Nemotron-3 8B and similar hybrid models (Jamba, Zamba).

Architectural strengths:
    - Mamba layers process sequences in O(N) time vs O(N²) for attention
    - Attention layers provide precise token-to-token lookup that SSMs lack
    - Combining both gives near-linear scaling with strong in-context learning
    - Mamba handles long-range dependencies efficiently (no KV cache growth)
    - Attention handles tasks requiring exact copying / retrieval

The hybrid pattern (e.g., Nemotron-3):
    - Every K-th layer is a full attention layer (e.g., every 4th)
    - Remaining layers are Mamba blocks
    - This gives most of Mamba's efficiency with attention's precision

Mamba (Selective State Space Model) key ideas:
    - Based on the state space equation: h'(t) = A·h(t) + B·x(t), y(t) = C·h(t)
    - "Selective" means B, C, and Δ (discretization step) are input-dependent
    - The model can choose what to remember/forget based on the input
    - Computed via a parallel scan for training efficiency

Components you will implement:
    1. SelectiveSSM       — the core selective state space model
    2. MambaBlock         — full Mamba block with conv + SSM + gating
    3. HybridMambaTransformer — full model with alternating Mamba/attention

Dependencies: torch
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ---------------------------------------------------------------------------
# PROVIDED helpers — do NOT modify
# ---------------------------------------------------------------------------

def _precompute_rope_frequencies(
    d_head: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cos/sin tables."""
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)
    cos = torch.cos(angles).repeat(1, 2)
    sin = torch.sin(angles).repeat(1, 2)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to a tensor."""
    d_half = x.shape[-1] // 2
    x_rotated = torch.cat([-x[..., d_half:], x[..., :d_half]], dim=-1)
    cos = cos[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    sin = sin[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    return x * cos + x_rotated * sin


class _CausalSelfAttention(nn.Module):
    """Causal self-attention — PROVIDED."""

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 2048):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        cos, sin = _precompute_rope_frequencies(self.d_head, max_seq_len)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer("mask", mask.view(1, 1, max_seq_len, max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q = self.W_q(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, self.cos, self.sin)
        k = _apply_rope(k, self.cos, self.sin)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(self.mask[:, :, :S, :S] == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)
        return self.W_o(out)


class _SwiGLUFeedForward(nn.Module):
    """SwiGLU FFN — PROVIDED."""

    def __init__(self, d_model: int, d_ff: Optional[int] = None):
        super().__init__()
        if d_ff is None:
            d_ff = int(8 / 3 * d_model)
            d_ff = ((d_ff + 63) // 64) * 64
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)
        self.W_up = nn.Linear(d_model, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_down(F.silu(self.W_gate(x)) * self.W_up(x))


class _AttentionBlock(nn.Module):
    """Pre-norm attention + FFN block — PROVIDED."""

    def __init__(self, d_model: int, num_heads: int, d_ff: Optional[int] = None,
                 max_seq_len: int = 2048):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, num_heads, max_seq_len)
        self.ffn_norm = nn.RMSNorm(d_model)
        self.ffn = _SwiGLUFeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ---------------------------------------------------------------------------
# YOUR implementations below
# ---------------------------------------------------------------------------

class SelectiveSSM(nn.Module):
    """Selective State Space Model — the core of Mamba.

    Classical SSMs use fixed A, B, C matrices to model sequences. Mamba makes
    B, C, and the discretization step Δ (delta) *input-dependent*, giving the
    model the ability to selectively remember or forget information.

    Continuous-time state space equation:
        h'(t) = A·h(t) + B·x(t)
        y(t)  = C·h(t)

    Discretized (using zero-order hold with step Δ):
        A_bar = exp(Δ · A)                      — (batch, seq, d_inner, d_state)
        B_bar = Δ · B                            — (batch, seq, d_inner, d_state)
        h[t]  = A_bar[t] * h[t-1] + B_bar[t] * x[t]   — recurrent scan
        y[t]  = C[t] · h[t]                             — output

    Parameters:
        - A: (d_inner, d_state) — learned log-space diagonal state matrix
          (stored as log(-A) for numerical stability, so A is always negative)
        - B_proj: Linear(d_inner -> d_state) — projects input to B
        - C_proj: Linear(d_inner -> d_state) — projects input to C
        - dt_proj: Linear(d_inner -> d_inner) — projects input to log(Δ)

    Implementation note: For simplicity, we use a sequential scan loop
    rather than the hardware-efficient parallel scan from the Mamba paper.
    """

    def __init__(self, d_inner: int, d_state: int = 16):
        """Initialize the selective SSM.

        Create:
            - A_log: nn.Parameter of shape (d_inner, d_state)
              Initialize as log of a range: log(arange(1, d_state+1))
              repeated for each d_inner dimension.
              Hint: torch.log(torch.arange(1, d_state+1).float())
                    .unsqueeze(0).repeat(d_inner, 1)
            - B_proj: nn.Linear(d_inner, d_state, bias=False)
            - C_proj: nn.Linear(d_inner, d_state, bias=False)
            - dt_proj: nn.Linear(d_inner, d_inner, bias=True)

        Store d_inner and d_state as instance attributes.

        Args:
            d_inner: Inner dimension (expanded model dim, typically 2*d_model).
            d_state: SSM state dimension (typically 16).
        """
        raise NotImplementedError("Implement SelectiveSSM.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the selective SSM.

        Steps:
            1. Project input to get B, C, and dt:
               B = self.B_proj(x)          — (batch, seq, d_state)
               C = self.C_proj(x)          — (batch, seq, d_state)
               dt = F.softplus(self.dt_proj(x))  — (batch, seq, d_inner)
               softplus ensures Δ is positive.

            2. Compute A from log-space:
               A = -torch.exp(self.A_log)  — (d_inner, d_state), always negative

            3. Discretize:
               For each time step t:
               A_bar[t] = exp(dt[t].unsqueeze(-1) * A)  — (batch, d_inner, d_state)
               B_bar[t] = dt[t].unsqueeze(-1) * B[:, t].unsqueeze(1)
                          — (batch, d_inner, d_state)

            4. Sequential scan:
               Initialize h = zeros(batch, d_inner, d_state)
               For t in range(seq_len):
                   h = A_bar[t] * h + B_bar[t] * x[:, t].unsqueeze(-1)
                   y[t] = (h * C[:, t].unsqueeze(1)).sum(-1)  — (batch, d_inner)

            5. Stack y into (batch, seq_len, d_inner) and return.

        Args:
            x: (batch, seq_len, d_inner)

        Returns:
            y: (batch, seq_len, d_inner)
        """
        raise NotImplementedError("Implement SelectiveSSM.forward")


class MambaBlock(nn.Module):
    """Full Mamba block with input projection, conv, SSM, and gating.

    The Mamba block processes input through two parallel branches:
        - SSM branch: project up -> short conv1d -> SiLU -> SelectiveSSM
        - Gate branch: project up -> SiLU

    Then combines: output = (SSM_branch * Gate_branch) projected down.

    This gating mechanism (similar to SwiGLU) allows the model to control
    information flow through the SSM.

    Architecture:
        x (d_model)
        ├── in_proj   -> z (d_inner)  -> SiLU(z)  [gate branch]
        └── in_proj   -> x' (d_inner) -> Conv1D -> SiLU -> SSM -> ssm_out  [SSM branch]
        output = out_proj(ssm_out * SiLU(z))

    The in_proj produces 2*d_inner outputs, split into the SSM input and gate.
    """

    def __init__(self, d_model: int, d_inner: Optional[int] = None,
                 d_state: int = 16, conv_kernel: int = 4):
        """Initialize the Mamba block.

        Create:
            - d_inner: if None, set to 2 * d_model (the expansion factor)
            - in_proj: nn.Linear(d_model, 2 * d_inner, bias=False)
              The output is split: first d_inner for SSM branch, last d_inner for gate
            - conv1d: nn.Conv1d(d_inner, d_inner, kernel_size=conv_kernel,
                                padding=conv_kernel-1, groups=d_inner, bias=True)
              groups=d_inner makes this a depthwise conv (each channel independently)
            - ssm: SelectiveSSM(d_inner, d_state)
            - out_proj: nn.Linear(d_inner, d_model, bias=False)
            - norm: nn.RMSNorm(d_model)

        Args:
            d_model: Model dimension.
            d_inner: Expanded inner dimension (default: 2 * d_model).
            d_state: SSM state dimension.
            conv_kernel: Kernel size for the 1D convolution.
        """
        raise NotImplementedError("Implement MambaBlock.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Mamba block.

        Steps:
            1. Store residual: residual = x
            2. Apply norm: x = self.norm(x)
            3. Project up: xz = self.in_proj(x) -> (batch, seq, 2*d_inner)
            4. Split: x_ssm, z = xz.chunk(2, dim=-1)
               x_ssm is for the SSM branch, z is for the gate branch

            5. SSM branch:
               a. Transpose for conv1d: x_ssm = x_ssm.transpose(1, 2)
                  -> (batch, d_inner, seq_len)
               b. Apply conv1d: x_ssm = self.conv1d(x_ssm)
               c. Truncate to original seq length: x_ssm = x_ssm[:, :, :seq_len]
                  (the causal padding adds extra elements)
               d. Transpose back: x_ssm = x_ssm.transpose(1, 2)
               e. Apply SiLU activation
               f. Pass through SSM: x_ssm = self.ssm(x_ssm)

            6. Gate branch:
               z = F.silu(z)

            7. Combine and project down:
               output = self.out_proj(x_ssm * z)

            8. Add residual: return residual + output

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        raise NotImplementedError("Implement MambaBlock.forward")


class HybridMambaTransformer(nn.Module):
    """Hybrid Mamba-Transformer model (Nemotron-3 / Jamba style).

    Alternates between Mamba blocks and full transformer attention blocks.
    The pattern follows Nemotron-3: every `attn_period`-th layer is an
    attention block, all others are Mamba blocks.

    Example with num_layers=8, attn_period=4:
        Layer 0: Mamba
        Layer 1: Mamba
        Layer 2: Mamba
        Layer 3: Attention  (every 4th, 0-indexed)
        Layer 4: Mamba
        Layer 5: Mamba
        Layer 6: Mamba
        Layer 7: Attention

    Architecture:
        1. Token embedding
        2. N layers: mix of MambaBlock and _AttentionBlock
        3. Final RMSNorm
        4. LM head (weight-tied with embedding)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: Optional[int] = None,
        d_state: int = 16,
        attn_period: int = 4,
        max_seq_len: int = 2048,
    ):
        """Initialize the hybrid model.

        Create:
            - embedding: nn.Embedding(vocab_size, d_model)
            - layers: nn.ModuleList of num_layers blocks
              For layer i (0-indexed):
                If (i + 1) % attn_period == 0: use _AttentionBlock
                Else: use MambaBlock
            - norm: nn.RMSNorm(d_model)
            - lm_head: nn.Linear(d_model, vocab_size, bias=False)
            Tie weights: self.lm_head.weight = self.embedding.weight

        Args:
            vocab_size: Vocabulary size.
            d_model: Model dimension.
            num_heads: Attention heads (only used in attention layers).
            num_layers: Total number of layers.
            d_ff: FFN dimension for attention blocks (None = auto).
            d_state: SSM state dimension for Mamba blocks.
            attn_period: Place an attention layer every this many layers.
            max_seq_len: Maximum sequence length.
        """
        raise NotImplementedError("Implement HybridMambaTransformer.__init__")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass: tokens in, logits out.

        Steps:
            1. Embed tokens
            2. Pass through each layer sequentially
            3. Apply final norm
            4. Project to vocab logits

        Args:
            input_ids: (batch, seq_len) integer token IDs

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        raise NotImplementedError("Implement HybridMambaTransformer.forward")
