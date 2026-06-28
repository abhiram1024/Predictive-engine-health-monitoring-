# Predictive Engine Health Monitoring using Deep Learning

Predicts the **Remaining Useful Life (RUL)** of aircraft turbofan engines from raw sensor streams using a stacked LSTM + multi-head self-attention model, trained on the NASA CMAPSS benchmark dataset. Includes MC Dropout uncertainty quantification and an interactive Streamlit dashboard.

---

## Results

| Subset | Conditions | RMSE | NASA Score | n_features |
|--------|-----------|------|------------|------------|
| FD001  | 1 (sea level) | **14.08** | 353.9 | 14 |
| FD002  | 6 (multi-regime) | 27.31 | 9349.7 | 17 |
| FD003  | 1 (sea level) | 16.15 | 480.2 | 14 |
| FD004  | 6 (multi-regime) | 28.14 | 6507.9 | 17 |

Target for FD001: RMSE ≤ 14.3 — **achieved**. FD002/FD004 are structurally harder (6 interleaved flight regimes, single terminal window per test engine); the model correctly detects multi-condition subsets and applies per-cluster normalisation.

---

## Architecture

```
Input [B, 30, 14/17]
    ↓
Stacked LSTM  (2 layers, hidden=128, dropout=0.3)
    ↓
Multi-Head Self-Attention  (4 heads, embed=128)
    ↓
Global Average Pooling  (over sequence dimension)
    ↓
FC head: Linear(128→64) → ReLU → Dropout → Linear(64→1)
    ↓
RUL prediction + MC Dropout uncertainty (50 forward passes)
```

**280,193 trainable parameters.**

---

## Dataset

NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation) — 4 subsets of turbofan engine run-to-failure data.

Download from the [NASA data repository](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6/about_data) and place files in `data/raw/`:

```
data/raw/
├── train_FD001.txt   test_FD001.txt   RUL_FD001.txt
├── train_FD002.txt   test_FD002.txt   RUL_FD002.txt
├── train_FD003.txt   test_FD003.txt   RUL_FD003.txt
└── train_FD004.txt   test_FD004.txt   RUL_FD004.txt
```

---

## Project Structure

```
Deep Learning/
├── config.yaml                   # All hyperparameters (single source of truth)
├── requirements.txt
├── train.py                      # Top-level training entry point
├── data/
│   └── raw/                      # CMAPSS source files (not tracked by git)
├── src/
│   ├── data/
│   │   ├── preprocess.py         # RUL target, feature selection, EWMA, z-score
│   │   └── dataset.py            # Sliding-window Dataset + DataLoader factory
│   ├── models/
│   │   ├── attention.py          # MultiHeadSelfAttention module
│   │   └── lstm_attention.py     # Full model (LSTM → Attention → GAP → FC)
│   ├── train.py                  # Trainer class (cosine LR, early stopping, checkpointing)
│   ├── evaluate.py               # RMSE + NASA asymmetric score
│   └── uncertainty.py            # MC Dropout inference, confidence intervals
├── app/
│   ├── streamlit_app.py          # Dashboard entry point
│   ├── utils.py                  # Cached loaders for model/data/predictions
│   └── components/
│       ├── rul_chart.py          # RUL curve + CI band plot
│       └── attention_heatmap.py  # Per-head attention heatmap
└── models/
    └── checkpoints/              # Saved best_FD001.pt … best_FD004.pt
```

---

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and PyTorch 2.1+. GPU (CUDA) is used automatically if available.

---

## Training

```bash
# Single subset
python train.py --subset FD001 --epochs 200

# Force re-run preprocessing (e.g. after changing preprocess.py)
python train.py --subset FD002 --epochs 200 --force-preprocess

# All four subsets
python train.py --subset FD001 --epochs 200 --force-preprocess
python train.py --subset FD002 --epochs 200 --force-preprocess
python train.py --subset FD003 --epochs 200 --force-preprocess
python train.py --subset FD004 --epochs 200 --force-preprocess
```

Training prints epoch-level metrics and saves the best validation checkpoint to `models/checkpoints/best_{subset}.pt`. Early stopping fires after 30 epochs without improvement.

---

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

Opens at **http://localhost:8501** with three tabs:

| Tab | Content |
|-----|---------|
| **RUL Prediction** | Predicted RUL curve (mean ± 95% CI) vs true RUL for any engine unit |
| **Attention Heatmap** | 30×30 self-attention weight matrix, switchable per head |
| **Sensor Dashboard** | Post-EWMA normalised sensor readings over the engine's lifecycle |

---

## Preprocessing Pipeline

1. **Feature selection** — Spearman rank correlation of each sensor vs cycle number across all training engines; keep the 14 sensors with highest |ρ| (constant sensors like s1, s5, s10, s16, s18, s19 are pruned automatically).
2. **EWMA smoothing** — Exponentially weighted moving average (α=0.1) per engine per sensor to suppress measurement noise.
3. **Operating condition detection** — FD001/FD003 have one flight regime (op1 altitude range < 1); FD002/FD004 have six. Detection uses the altitude range of op1 in the training set.
4. **Normalisation**:
   - *Single-condition* (FD001/FD003): global z-score fit on training data.
   - *Multi-condition* (FD002/FD004): K-means (k=6) clusters the three operating settings; a separate StandardScaler is fit per cluster. At inference, each test row is assigned to the nearest centroid. Additionally, globally normalised op1/op2/op3 are appended as explicit regime features (14→17 features).
5. **RUL target** — Piecewise linear: flat plateau at max_rul=125 for early healthy cycles, linearly decreasing to 0 at the last observed cycle.
6. **Sliding windows** — 30-cycle windows (stride 1 for train/val; one terminal window per engine for test).

---

## Key Design Choices

**Piecewise RUL target (plateau at 125).** Raw RUL increases monotonically toward the start of each engine's life, but sensors in healthy operation are indistinguishable. Capping at 125 prevents the model from learning to predict arbitrary high values for healthy engines.

**MC Dropout uncertainty.** At inference, the FC-head dropout is re-enabled and 50 forward passes are run. The mean gives the point estimate; the standard deviation gives a calibrated uncertainty. This is simpler than full Bayesian inference while producing useful confidence intervals for maintenance scheduling.

**NASA asymmetric score.** The loss function for evaluation penalises late predictions (predicting more RUL than there is) more heavily than early predictions, matching real maintenance economics where a false "engine is fine" is more dangerous than a false alarm.

---

## Hyperparameters

See `config.yaml` for the full configuration. Key values:

| Parameter | Value |
|-----------|-------|
| Window size | 30 cycles |
| Max RUL cap | 125 cycles |
| EWMA alpha | 0.1 |
| LSTM layers | 2 |
| LSTM hidden | 128 |
| Attention heads | 4 |
| Batch size | 256 |
| Optimizer | Adam, lr=1e-3 |
| Scheduler | CosineAnnealingLR |
| Early stopping patience | 30 epochs |
| MC Dropout samples | 50 |

---

## Limitations

- **FD002/FD004 RMSE (~27–28)** is above published state-of-art (~15–17) for this architecture class. The gap is mainly due to only 30 terminal cycles being available per test engine in a 6-regime environment — the model must estimate absolute health state from a short window without trajectory context. Larger models (256 hidden, 3–4 layers) trained for 500+ epochs typically close this gap.
- Checkpoints are not tracked in git (see `.gitignore`). Re-run training to reproduce results.
