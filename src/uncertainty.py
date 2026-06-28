"""
MC Dropout uncertainty quantification.

Runs N stochastic forward passes with the FC-head Dropout active and computes
the empirical mean and standard deviation over predictions. These are used to
derive 95% confidence intervals for each RUL estimate.
"""

from __future__ import annotations

import numpy as np
import torch


def mc_dropout_predict(
    model: torch.nn.Module,
    X: torch.Tensor,
    n_samples: int = 50,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Args:
        model:     LSTMAttentionModel with enable_mc_dropout() called beforehand
        X:         Input tensor [B, seq_len, n_features]
        n_samples: Number of stochastic forward passes
        device:    Torch device

    Returns:
        mean: [B] mean predicted RUL
        std:  [B] standard deviation across samples
    """
    model.enable_mc_dropout()
    samples = []
    with torch.no_grad():
        for _ in range(n_samples):
            pred = model(X.to(device)).squeeze(-1).cpu().numpy()
            samples.append(pred)
    samples = np.stack(samples, axis=0)  # [n_samples, B]
    return samples.mean(axis=0), samples.std(axis=0)


def confidence_interval(
    mean: np.ndarray,
    std: np.ndarray,
    z: float = 1.96,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gaussian 95% CI from MC Dropout posterior.

    Returns (lower_bound, upper_bound) clipped to [0, ∞).
    """
    lower = np.maximum(mean - z * std, 0.0)
    upper = mean + z * std
    return lower, upper


def predict_rul_curve(
    model: torch.nn.Module,
    engine_df,
    feature_cols: list[str],
    window_size: int,
    n_mc_samples: int,
    device: torch.device,
) -> dict:
    """
    Predict RUL at every observed cycle for a single engine unit.

    For cycles < window_size, the sequence is zero-padded on the left.
    Returns a dict ready for plotting.
    """
    import pandas as pd

    data = engine_df[feature_cols].values.astype(np.float32)
    rul_true = engine_df["rul"].values.astype(np.float32) if "rul" in engine_df.columns else None
    cycles = engine_df["cycle"].values
    n = len(data)

    means, stds = [], []
    for end in range(1, n + 1):
        seq = data[:end]
        if len(seq) < window_size:
            pad = np.zeros((window_size - len(seq), data.shape[1]), dtype=np.float32)
            seq = np.vstack([pad, seq])
        else:
            seq = seq[-window_size:]
        X = torch.from_numpy(seq).unsqueeze(0)  # [1, window_size, F]
        mu, sigma = mc_dropout_predict(model, X, n_samples=n_mc_samples, device=device)
        means.append(float(mu[0]))
        stds.append(float(sigma[0]))

    means = np.array(means)
    stds = np.array(stds)
    lower, upper = confidence_interval(means, stds)

    return {
        "cycles": cycles,
        "rul_mean": means,
        "rul_std": stds,
        "ci_lower": lower,
        "ci_upper": upper,
        "rul_true": rul_true,
    }
