"""
Solution 02: Multi-Head Attention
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
    """Compute scaled dot-product attention."""
    d_k = query.size(-1)

    # Compute attention scores: Q @ K^T / sqrt(d_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # Apply mask: True/1 = keep, False/0 = mask out
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # Softmax to get attention weights
    attention_weights = F.softmax(scores, dim=-1)

    # Apply dropout
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    # Compute output
    output = torch.matmul(attention_weights, value)

    return output, attention_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention mechanism."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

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
        batch_size = query.size(0)

        # 1. Linear projections
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 2. Reshape to (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. Apply attention
        output, attention_weights = scaled_dot_product_attention(
            Q, K, V, mask=mask, dropout=self.dropout
        )

        # 4. Reshape back: (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        output = (
            output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        )

        # 5. Output projection
        output = self.W_o(output)

        return output


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_heads
        self.num_queries_per_kv = num_heads // num_kv_heads

        # Q projection: full size (d_model -> num_heads * d_k = d_model)
        self.W_q = nn.Linear(d_model, num_heads * self.d_k)
        # K, V projections: smaller (d_model -> num_kv_heads * d_k)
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
        batch_size = query.size(0)

        # 1. Project Q, K, V
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 2. Reshape Q to (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. Reshape K, V to (batch, num_kv_heads, seq_len, d_k)
        K = K.view(batch_size, -1, self.num_kv_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_kv_heads, self.d_k).transpose(1, 2)

        # 4. Expand K, V to match num_heads by repeating each KV head
        # (batch, num_kv_heads, seq, d_k) -> (batch, num_heads, seq, d_k)
        K = K.repeat_interleave(self.num_queries_per_kv, dim=1)
        V = V.repeat_interleave(self.num_queries_per_kv, dim=1)

        # 5. Apply attention
        output, _ = scaled_dot_product_attention(Q, K, V, mask=mask, dropout=self.dropout)

        # 6. Reshape back and project output
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(output)


class MultiHeadLatentAttention(nn.Module):
    """Multi-Head Latent Attention (MLA)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_compress: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_compress = d_compress

        # Standard query projection
        self.W_q = nn.Linear(d_model, d_model)

        # KV compression: down-project to latent, then up-project to K and V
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
        batch_size = query.size(0)

        # 1. Project Q normally
        Q = self.W_q(query)

        # 2. Compress KV input to latent
        c = self.W_down_kv(key)

        # 3. Expand latent to K and V
        K = self.W_up_k(c)
        V = self.W_up_v(c)

        # 4. Reshape to (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 5. Apply attention
        output, _ = scaled_dot_product_attention(Q, K, V, mask=mask, dropout=self.dropout)

        # 6. Reshape back and project output
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(output)
