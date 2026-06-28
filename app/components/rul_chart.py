"""RUL prediction curve with MC Dropout confidence bands."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def render_rul_chart(
    cycles: np.ndarray,
    rul_mean: np.ndarray,
    rul_std: np.ndarray,
    rul_true: np.ndarray | None = None,
    show_ci: bool = True,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(cycles, rul_mean, color="#1f77b4", linewidth=2, label="Predicted RUL (mean)")

    if show_ci:
        lower_68 = np.maximum(rul_mean - rul_std, 0)
        upper_68 = rul_mean + rul_std
        lower_95 = np.maximum(rul_mean - 1.96 * rul_std, 0)
        upper_95 = rul_mean + 1.96 * rul_std
        ax.fill_between(cycles, lower_95, upper_95, alpha=0.15, color="#1f77b4", label="95% CI")
        ax.fill_between(cycles, lower_68, upper_68, alpha=0.30, color="#1f77b4", label="68% CI")

    if rul_true is not None:
        ax.plot(cycles, rul_true, color="#d62728", linewidth=1.5,
                linestyle="--", label="True RUL")

    ax.set_xlabel("Engine Cycle", fontsize=11)
    ax.set_ylabel("RUL (cycles)", fontsize=11)
    ax.set_title("Remaining Useful Life Prediction", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig
