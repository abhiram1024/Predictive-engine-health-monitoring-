"""
Stacked LSTM + Multi-Head Self-Attention model for RUL prediction.

Architecture:
    Input [B, seq_len, n_features]
    → Stacked LSTM (lstm_num_layers layers, lstm_hidden_size units)
    → MultiHeadSelfAttention (attention_heads heads)
    → Global average pool over seq_len
    → FC head: Linear → ReLU → Dropout → Linear → scalar RUL

MC Dropout for uncertainty estimation:
    Call enable_mc_dropout() before inference to keep only the FC-head
    Dropout active while the model is in eval mode. This prevents the LSTM
    from injecting noise into hidden states (which would corrupt sequence
    modelling) while still providing stochastic samples from the output head.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.attention import MultiHeadSelfAttention


class LSTMAttentionModel(nn.Module):
    def __init__(
        self,
        n_features: int,
        lstm_hidden_size: int = 128,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.3,
        attention_heads: int = 4,
        attention_dropout: float = 0.1,
        fc_hidden_size: int = 64,
        **kwargs,  # absorbs extra config keys safely
    ) -> None:
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.attention = MultiHeadSelfAttention(
            embed_dim=lstm_hidden_size,
            num_heads=attention_heads,
            dropout=attention_dropout,
        )

        self.dropout = nn.Dropout(p=lstm_dropout)

        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden_size, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(p=lstm_dropout),
            nn.Linear(fc_hidden_size, 1),
        )

        self._last_attn_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, seq_len, n_features]

        Returns:
            predictions: [B, 1]
        """
        lstm_out, _ = self.lstm(x)                          # [B, seq_len, H]
        attn_out, attn_weights = self.attention(lstm_out)   # [B, seq_len, H], [B, heads, S, S]
        self._last_attn_weights = attn_weights.detach()
        pooled = attn_out.mean(dim=1)                       # [B, H]
        pooled = self.dropout(pooled)
        return self.fc(pooled)                              # [B, 1]

    def forward_with_attention(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass that also returns attention weights.

        Used by Streamlit dashboard and notebooks for heatmap visualisation.

        Returns:
            predictions:  [B, 1]
            attn_weights: [B, num_heads, seq_len, seq_len]
        """
        preds = self.forward(x)
        return preds, self._last_attn_weights

    def enable_mc_dropout(self) -> None:
        """
        Put model in eval mode then re-enable all nn.Dropout layers.

        This activates MC Dropout for uncertainty estimation:
        - LSTM dropout is off (respects eval mode — no noise in hidden states)
        - FC-head Dropout stays on (provides stochastic samples for CI)
        """
        self.eval()
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()
