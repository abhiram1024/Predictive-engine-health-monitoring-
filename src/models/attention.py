"""
Multi-head self-attention module wrapping nn.MultiheadAttention.

Returns both the attended output and per-head attention weights so
the Streamlit dashboard can render heatmaps without a second forward pass.

Key flag: average_attn_weights=False (requires PyTorch >= 1.12) returns
weights shaped [B, num_heads, seq_len, seq_len] instead of the averaged
[B, seq_len, seq_len], which is needed for per-head visualisation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, seq_len, embed_dim]

        Returns:
            output:       [B, seq_len, embed_dim]
            attn_weights: [B, num_heads, seq_len, seq_len]
        """
        output, attn_weights = self.attn(
            x, x, x,
            need_weights=True,
            average_attn_weights=False,  # per-head weights
        )
        return output, attn_weights
