"""Multi-head attention heatmap visualisation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def render_attention_heatmap(
    attn_weights: np.ndarray,  # [num_heads, seq_len, seq_len]
    head_idx: int | None = None,  # None = average over all heads
    title_suffix: str = "",
) -> plt.Figure:
    """
    Renders a seaborn heatmap of attention weights.

    Rows = query timesteps, columns = key timesteps.
    Brighter = stronger attention mass.
    """
    if head_idx is None:
        weights = attn_weights.mean(axis=0)
        head_label = "Average (all heads)"
    else:
        weights = attn_weights[head_idx]
        head_label = f"Head {head_idx}"

    seq_len = weights.shape[0]
    tick_step = max(1, seq_len // 10)
    tick_labels = [str(i) if i % tick_step == 0 else "" for i in range(seq_len)]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        weights,
        ax=ax,
        cmap="Blues",
        vmin=0.0,
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        cbar_kws={"label": "Attention weight"},
    )
    ax.set_xlabel("Key timestep (attended to)", fontsize=10)
    ax.set_ylabel("Query timestep", fontsize=10)
    ax.set_title(f"Self-Attention — {head_label}{title_suffix}", fontsize=12)
    fig.tight_layout()
    return fig
