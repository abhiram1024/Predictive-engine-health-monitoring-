"""
Evaluation metrics for RUL prediction.

RMSE — standard regression metric.
NASA asymmetric score — heavily penalises late predictions (d > 0) over
early predictions (d < 0) because late predictions give no warning before
failure. The scoring function is:

    d = y_pred - y_true
    s_i = exp(-d/13) - 1   if d < 0  (early: mild penalty)
          exp(d/10)  - 1   if d >= 0 (late:  exponential penalty)
    S = sum(s_i)

Target on FD001: RMSE ≈ 14.3, NASA score ≈ 287.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    d = y_pred - y_true
    scores = np.where(d < 0, np.expm1(-d / 13.0), np.expm1(d / 10.0))
    return float(np.sum(scores))


class Evaluator:
    def __init__(self, config: dict) -> None:
        self.config = config

    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        device: torch.device,
    ) -> dict:
        """Run evaluation and return metrics + raw arrays."""
        model.eval()
        y_preds, y_trues = [], []
        for X, y in loader:
            preds = model(X.to(device)).squeeze(-1).cpu().numpy()
            y_preds.extend(preds.tolist())
            y_trues.extend(y.numpy().tolist())

        y_pred = np.array(y_preds)
        y_true = np.array(y_trues)

        return {
            "rmse": rmse(y_true, y_pred),
            "nasa_score": nasa_score(y_true, y_pred),
            "y_pred": y_pred,
            "y_true": y_true,
        }

    def print_report(self, results: dict, split: str = "Test") -> None:
        eval_cfg = self.config.get("evaluation", {})
        target_rmse = eval_cfg.get("target_rmse_fd001", None)
        target_nasa = eval_cfg.get("target_nasa_fd001", None)

        print(f"\n{'='*45}")
        print(f"  {split} Evaluation — {self.config['dataset']['subset']}")
        print(f"{'='*45}")
        print(f"  RMSE       : {results['rmse']:.4f}"
              + (f"  (target <= {target_rmse})" if target_rmse else ""))
        print(f"  NASA Score : {results['nasa_score']:.2f}"
              + (f"  (target <= {target_nasa})" if target_nasa else ""))
        print(f"{'='*45}\n")
