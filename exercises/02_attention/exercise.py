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
    
    d_k = query.shape[-1]
    scores = query @ key.transpose() / torch.sqrt(d_k) # seq_len_q x seq_len_k
    scores = torch.where(mask == 1, scores, 1e-9)
    attn = torch.sofmax(scores)
    if dropout:
        attn = dropout(attn)
    output = attn @ value
    return output


    seq_len_q x d_k -> d_k x d_v 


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
