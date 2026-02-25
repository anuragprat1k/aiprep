"""
Exercise 02: Multi-Head Attention
=================================

Implement the core attention mechanism used in all transformer models.
This is arguably the most important component to understand deeply.

The attention mechanism computes:
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Multi-head attention splits the input into multiple "heads", applies
attention independently in each head, then concatenates and projects.

Dependencies: torch
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention.

    This is the fundamental attention operation:
        1. Compute attention scores: scores = Q @ K^T / sqrt(d_k)
        2. Apply mask (if provided): set masked positions to -inf BEFORE softmax
        3. Apply softmax to get attention weights
        4. Apply dropout to attention weights (if provided)
        5. Compute output: output = weights @ V

    Masking convention:
        - mask contains True/1 for positions to KEEP and False/0 for positions to MASK OUT
        - Masked positions should be set to a very large negative number (e.g., -1e9)
          before softmax so they become ~0 after softmax

    Args:
        query:   (batch, num_heads, seq_len_q, d_k)
        key:     (batch, num_heads, seq_len_k, d_k)
        value:   (batch, num_heads, seq_len_k, d_v)
        mask:    Optional boolean or float tensor, broadcastable to
                 (batch, num_heads, seq_len_q, seq_len_k).
                 True/1 = keep, False/0 = mask out.
        dropout: Optional nn.Dropout module to apply to attention weights.

    Returns:
        output: (batch, num_heads, seq_len_q, d_v)
        attention_weights: (batch, num_heads, seq_len_q, seq_len_k)
    """
    d_k = query.shape[-1]
    scores = query @ key.transpose(-2, -1) / math.sqrt(d_k) # seq_len_q x seq_len_k
    if mask is not None:
        # scores = torch.where(mask == 0, -1e-9, scores)
        scores = scores.masked_fill(mask == 0, -1e9)
    # attn = torch.sofmax(scores, dim = -1)
    attn = F.softmax(scores, dim=-1)
    if dropout:
        attn = dropout(attn)
    output = attn @ value
    return output, attn


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention mechanism.

    Multi-head attention allows the model to attend to information from
    different representation subspaces at different positions.

    Architecture:
        1. Project Q, K, V through separate linear layers
        2. Split into num_heads heads (reshape, not separate parameters per head)
        3. Apply scaled dot-product attention to each head
        4. Concatenate heads
        5. Project through output linear layer

    The key insight: instead of having separate W_Q, W_K, W_V per head,
    we use a single large linear layer and reshape. This is mathematically
    equivalent but more efficient.

    Dimensions:
        - d_model: total model dimension (e.g., 768)
        - num_heads: number of attention heads (e.g., 12)
        - d_k = d_model // num_heads: dimension per head (e.g., 64)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        """Initialize Multi-Head Attention.

        Create four linear projections:
        - W_q: (d_model, d_model) for queries
        - W_k: (d_model, d_model) for keys
        - W_v: (d_model, d_model) for values
        - W_o: (d_model, d_model) for output projection

        Args:
            d_model: Model dimension. Must be divisible by num_heads.
            num_heads: Number of attention heads.
            dropout: Dropout probability for attention weights.

        Raises:
            AssertionError: If d_model is not divisible by num_heads.
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model indivisible by num_heads"
        
        self.d_model = d_model
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass of multi-head attention.

        Steps:
            1. Apply linear projections: Q = W_q(query), K = W_k(key), V = W_v(value)
            2. Reshape from (batch, seq_len, d_model) to (batch, num_heads, seq_len, d_k)
               Hint: reshape to (batch, seq_len, num_heads, d_k) then transpose dims 1,2
            3. Apply scaled_dot_product_attention
            4. Reshape back: (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
               Hint: transpose dims 1,2 then use contiguous().view(...)
            5. Apply output projection W_o

        Args:
            query: (batch, seq_len_q, d_model)
            key:   (batch, seq_len_k, d_model)
            value: (batch, seq_len_k, d_model)
            mask:  Optional mask tensor. For causal masking, this should be a
                   lower triangular matrix of shape (1, 1, seq_len, seq_len).

        Returns:
            output: (batch, seq_len_q, d_model)
        """
        batch_size = query.size(0)

        # 1. 
        q, k, v = self.W_q(query), self.W_k(key), self.W_v(value)

        # 2.
        q = q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. 
        output, attention = scaled_dot_product_attention(
            query=q, key=k, value=v, mask=mask, dropout=self.dropout
        )

        # 4. Reshape back: (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
            #    Hint: transpose dims 1,2 then use contiguous().view(...)
            # output: (batch, num_heads, seq_len_q, d_v)
        output = (output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model))

        # 5. Apply output projection W_o batch, d_model, d_model x batch, seq_len, d_model
        return self.W_o(output)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) — Ainslie et al., 2023.

    WHY: Standard MHA caches separate K,V for every head. During autoregressive
    inference the KV cache grows as (batch * num_heads * seq_len * d_k) and
    becomes the dominant memory bottleneck for long sequences.

    GQA reduces the KV cache by using *fewer* KV heads than query heads.
    Groups of query heads share the same K,V projections, so cache size scales
    with num_kv_heads instead of num_heads.

    Special cases:
        - num_kv_heads == num_heads  →  standard MHA (no sharing)
        - num_kv_heads == 1          →  Multi-Query Attention (MQA, Shazeer 2019)

    Architecture:
        1. Project Q with shape (d_model → num_heads * d_k)       — same as MHA
        2. Project K, V with shape (d_model → num_kv_heads * d_k) — SMALLER
        3. Reshape Q to (batch, num_heads, seq, d_k)
        4. Reshape K, V to (batch, num_kv_heads, seq, d_k)
        5. Expand K, V so each KV head is repeated for its group of query heads
        6. Run scaled dot-product attention
        7. Concat heads and project output

    KV cache saving: num_kv_heads / num_heads of MHA's cache
    (e.g., 8 query heads with 2 KV heads → 25% of MHA cache)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
    ):
        """Initialize Grouped-Query Attention.

        Create projections:
        - W_q: (d_model, num_heads * d_k)     — full size
        - W_k: (d_model, num_kv_heads * d_k)  — smaller
        - W_v: (d_model, num_kv_heads * d_k)  — smaller
        - W_o: (d_model, d_model)

        Args:
            d_model: Model dimension. Must be divisible by num_heads.
            num_heads: Number of query heads.
            num_kv_heads: Number of key/value heads. Must evenly divide num_heads.
            dropout: Dropout probability for attention weights.

        Raises:
            AssertionError: If d_model % num_heads != 0 or num_heads % num_kv_heads != 0.
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model should be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads should be divisible by num_kv_heads"

        self.d_model = d_model
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass of grouped-query attention.

        Steps:
            1. Project Q, K, V through their respective linear layers
            2. Reshape Q to (batch, num_heads, seq_len, d_k)
            3. Reshape K, V to (batch, num_kv_heads, seq_len, d_k)
            4. Expand K, V: repeat each KV head (num_heads // num_kv_heads) times
               so shape becomes (batch, num_heads, seq_len, d_k)
               Hint: use expand() + reshape(), or repeat_interleave()
            5. Apply scaled_dot_product_attention
            6. Reshape back to (batch, seq_len, d_model) and apply W_o

        Args:
            query: (batch, seq_len_q, d_model)
            key:   (batch, seq_len_k, d_model)
            value: (batch, seq_len_k, d_model)
            mask:  Optional mask tensor.

        Returns:
            output: (batch, seq_len_q, d_model)
        """
        q, k, v = self.W_q(query), self.W_k(key), self.W_v(value) #  B, T, d_model x d_model, d_model -> B, T, d_model
        B = query.size(0)
        # convert Q from (B,T,d_model) to (B,T,num_heads,d_k) to (B,num_heads,T,d_k)
        q = q.view(B, -1, self.num_heads, self.d_k).transpose(1,2)
        # Reshape K, V to (batch, num_kv_heads, seq_len, d_k)
        k = k.view(B, -1, self.num_kv_heads, self.d_k).transpose(1,2)
        v = v.view(B, -1, self.num_kv_heads, self.d_k).transpose(1,2)

        num_rep = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(num_rep, dim=1)
        v = v.repeat_interleave(num_rep, dim=1)

        output, _ = scaled_dot_product_attention(query=q, key=k, value=v, mask=mask, dropout=self.dropout)
        # Reshape back to (batch, seq_len, d_model) and apply W_o
        # output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = output.transpose(1,2).contiguous().view(B, -1, self.d_model)
        return self.W_o(output)



class MultiHeadLatentAttention(nn.Module):
    """Multi-Head Latent Attention (MLA) — DeepSeek-V2, 2024.

    WHY: Even with GQA, the KV cache still stores vectors of size d_model per
    token (one K and one V). For very long contexts (100k+ tokens) this is
    still prohibitive. MLA compresses K and V into a *single* low-rank latent
    vector per token, dramatically shrinking the cache.

    Key idea:
        Instead of caching K and V (total 2 * d_model per token), we cache a
        compressed latent c of size d_compress << d_model, then expand it back
        to K, V at attention time.

    Architecture:
        x → W_down_kv (d_model → d_compress) → c  [THIS is what gets cached]
        c → W_up_k   (d_compress → d_model)  → K
        c → W_up_v   (d_compress → d_model)  → V
        x → W_q      (d_model → d_model)     → Q  [queries projected normally]

    Cache saving: from 2 * d_model to d_compress per token
    (e.g., d_model=4096, d_compress=512 → 8x compression)

    Note: This is a simplified version focused on the core compression idea.
    The full DeepSeek-V2 MLA also uses decoupled RoPE and query compression,
    omitted here for clarity.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_compress: int,
        dropout: float = 0.0,
    ):
        """Initialize Multi-Head Latent Attention.

        Create projections:
        - W_q:       (d_model, d_model)        — standard query projection
        - W_down_kv: (d_model, d_compress)      — compress input to latent
        - W_up_k:    (d_compress, d_model)       — expand latent to keys
        - W_up_v:    (d_compress, d_model)       — expand latent to values
        - W_o:       (d_model, d_model)          — output projection

        Args:
            d_model: Model dimension. Must be divisible by num_heads.
            num_heads: Number of attention heads.
            d_compress: Latent dimension for KV compression. Should be < d_model.
            dropout: Dropout probability for attention weights.
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_compress = d_compress
        self.W_q = nn.Linear(d_model, d_model)
        self.W_down_kv = nn.Linear(d_model, d_compress)
        self.W_up_k = nn.Linear(d_compress, d_model)
        self.W_up_v = nn.Linear(d_compress, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass of multi-head latent attention.

        Steps:
            1. Project Q normally: Q = W_q(query)
            2. Compress KV input to latent: c = W_down_kv(key)
               (In self-attention key == query, but we keep the interface general)
            3. Expand latent to K and V: K = W_up_k(c), V = W_up_v(c)
            4. Reshape Q, K, V to (batch, num_heads, seq_len, d_k)
            5. Apply scaled_dot_product_attention
            6. Reshape back to (batch, seq_len, d_model) and apply W_o

        Args:
            query: (batch, seq_len_q, d_model)
            key:   (batch, seq_len_k, d_model)
            value: (batch, seq_len_k, d_model)  — not used directly; KV comes from key
            mask:  Optional mask tensor.

        Returns:
            output: (batch, seq_len_q, d_model)
        """
        batch_size = query.size(0)
        q = self.W_q(query) # (d_model,d_model) x (B, T, d_model) -> B, T, d_model
        c = self.W_down_kv(key) # (d_model, d_c) x (B, T, d_model) -> B, T, d_c
        k, v = self.W_up_k(c), self.W_up_v(c) # d_c, d_model x B, T, d_c -> B, T, d_model
        # Reshape Q, K, V to (batch, num_heads, seq_len, d_k)
        q = q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        k = k.view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        v = v.view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)

        output, _ = scaled_dot_product_attention(query=q, key=k, value=v, mask=mask, dropout=self.dropout)

        # Reshape back to (batch, seq_len, d_model) and apply W_o
        output = output.transpose(1,2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(output)