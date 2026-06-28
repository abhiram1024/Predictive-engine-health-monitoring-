"""
Top-level training entry point.

Usage:
    python train.py
    python train.py --subset FD002
    python train.py --config config.yaml --subset FD001 --epochs 150

Steps:
    1. Load config
    2. Seed everything for reproducibility
    3. Run preprocessing pipeline (skip if processed files already exist)
    4. Build DataLoaders
    5. Instantiate model
    6. Train with cosine annealing
    7. Evaluate best checkpoint on test set
    8. Save training history to CSV
"""

from __future__ import annotations

import argparse
import csv
import os
import random

# Must be set before importing numpy or torch to prevent OpenMP/MKL thread conflict
# that causes STATUS_ACCESS_VIOLATION segfault on Windows with CUDA PyTorch builds.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np   # numpy before torch to avoid MKL conflict
import pandas as pd  # noqa: F401 — ensures pandas initialises before torch
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def processed_files_exist(config: dict) -> bool:
    ds = config["dataset"]
    subset = ds["subset"]
    processed_dir = ds["processed_dir"]
    required = [
        f"{subset}_train.pkl",
        f"{subset}_val.pkl",
        f"{subset}_test.pkl",
        f"{subset}_features.json",
        f"{subset}_norm_stats.json",
    ]
    return all(os.path.exists(os.path.join(processed_dir, f)) for f in required)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CMAPSS RUL prediction model")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--subset", default=None, help="Override config dataset.subset")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs")
    parser.add_argument("--force-preprocess", action="store_true",
                        help="Re-run preprocessing even if processed files exist")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.subset:
        config["dataset"]["subset"] = args.subset
    if args.epochs:
        config["training"]["epochs"] = args.epochs
        config["training"]["T_max"] = args.epochs

    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Preprocessing ────────────────────────────────────────────────────
    if args.force_preprocess or not processed_files_exist(config):
        from src.data.preprocess import run_pipeline
        run_pipeline(config)
    else:
        subset = config["dataset"]["subset"]
        print(f"Processed files found for {subset}, skipping preprocessing. "
              "Use --force-preprocess to re-run.")

    # ── DataLoaders ───────────────────────────────────────────────────────
    from src.data.dataset import make_dataloaders
    train_loader, val_loader, test_loader, feature_cols = make_dataloaders(config)
    n_features = len(feature_cols)
    print(f"Features ({n_features}): {feature_cols}")

    # ── Model ─────────────────────────────────────────────────────────────
    from src.models.lstm_attention import LSTMAttentionModel
    model = LSTMAttentionModel(n_features=n_features, **config["model"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # ── Train ─────────────────────────────────────────────────────────────
    from src.evaluate import Evaluator
    from src.train import Trainer

    evaluator = Evaluator(config)
    trainer = Trainer(model, config, train_loader, val_loader, device)
    history = trainer.train(config["training"]["epochs"], evaluator)

    # ── Save training history ─────────────────────────────────────────────
    history_path = os.path.join(
        config["training"]["checkpoint_dir"],
        f"history_{config['dataset']['subset']}.csv"
    )
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"Training history saved to {history_path}")

    # ── Evaluate best checkpoint on test set ──────────────────────────────
    subset = config["dataset"]["subset"]
    ckpt_path = os.path.join(config["training"]["checkpoint_dir"], f"best_{subset}.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    results = evaluator.evaluate(model, test_loader, device)
    evaluator.print_report(results, split="Test")


if __name__ == "__main__":
    main()
