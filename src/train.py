"""
Training loop with cosine annealing LR scheduling and best-checkpoint saving.
"""

from __future__ import annotations

import os
from typing import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluate import Evaluator


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        config: dict,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
    ) -> None:
        train_cfg = config["training"]

        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=train_cfg["lr"],
            weight_decay=train_cfg["weight_decay"],
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=train_cfg["T_max"],
            eta_min=train_cfg["eta_min"],
        )
        self.checkpoint_dir = train_cfg["checkpoint_dir"]
        self.best_val_rmse = float("inf")
        self.history: list[dict] = []

        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for X, y in self.train_loader:
            X, y = X.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            preds = self.model(X).squeeze(-1)
            loss = self.criterion(preds, y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item() * len(y)
        return total_loss / len(self.train_loader.dataset)

    def train(
        self,
        n_epochs: int,
        evaluator: Evaluator,
        patience: int = 30,
        callback: Callable[[int, dict], None] | None = None,
    ) -> list[dict]:
        subset = evaluator.config["dataset"]["subset"]
        epochs_no_improve = 0

        for epoch in tqdm(range(1, n_epochs + 1), desc=f"Training [{subset}]"):
            train_loss = self._train_epoch()
            val_results = evaluator.evaluate(self.model, self.val_loader, self.device)
            self.scheduler.step()

            current_lr = self.scheduler.get_last_lr()[0]
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_results["rmse"] ** 2,
                "val_rmse": val_results["rmse"],
                "val_nasa": val_results["nasa_score"],
                "lr": current_lr,
            }
            self.history.append(record)

            if val_results["rmse"] < self.best_val_rmse:
                self.best_val_rmse = val_results["rmse"]
                epochs_no_improve = 0
                ckpt_path = os.path.join(self.checkpoint_dir, f"best_{subset}.pt")
                torch.save(self.model.state_dict(), ckpt_path)
            else:
                epochs_no_improve += 1

            if epoch % 10 == 0 or epoch == 1:
                tqdm.write(
                    f"  Epoch {epoch:4d} | Train MSE: {train_loss:.4f} | "
                    f"Val RMSE: {val_results['rmse']:.4f} | "
                    f"NASA: {val_results['nasa_score']:.1f} | "
                    f"LR: {current_lr:.2e}"
                )

            if callback:
                callback(epoch, record)

            if epochs_no_improve >= patience:
                tqdm.write(f"\n  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

        print(f"\nBest val RMSE: {self.best_val_rmse:.4f}")
        return self.history
