# Code Deep Dive — Predictive Engine Health Monitoring (RUL Prediction)

This document explains **every piece of this codebase in depth**: what it does, why it's written the way it is, the exact math/algorithms behind it, and the libraries/tools involved. Code is pasted alongside each explanation so you never have to flip back to the source to follow along.

---

## 1. The Problem This Code Solves

This project predicts the **Remaining Useful Life (RUL)** of aircraft turbofan engines — i.e., "how many more operating cycles until this engine fails?" — from streams of sensor readings (temperatures, pressures, fan speeds, etc.).

It's trained on **NASA's C-MAPSS dataset** (Commercial Modular Aero-Propulsion System Simulation), a synthetic but widely-used benchmark for Prognostics and Health Management (PHM) research. The dataset simulates a fleet of turbofan engines, each starting with unknown (but "normal") manufacturing variation, running until a fault develops and grows until failure.

The model is a **stacked LSTM + multi-head self-attention regression network**, trained to map a 30-cycle window of sensor readings to a single scalar: predicted RUL. On top of the point prediction, the code adds **MC Dropout** to produce a calibrated confidence interval, and ships a **Streamlit dashboard** to visualize predictions, uncertainty, and attention patterns interactively.

---

## 2. The Dataset — NASA C-MAPSS

Raw files live in `data/raw/` and are plain space-delimited text files with **26 columns and no header**:

```
1) unit_id        — which engine (1..100 for FD001, more for FD002/FD004)
2) cycle           — time index within that engine's life (1, 2, 3, ...)
3) op1, op2, op3   — three "operational settings" (altitude, Mach number, throttle-ish)
4) s1 .. s21       — 21 sensor measurements (temperatures, pressures, speeds, ratios)
```

From `data/raw/readme.txt` (the official NASA description, verbatim):

```
Data Set: FD001   Train: 100   Test: 100   Conditions: ONE (Sea Level)     Fault Modes: ONE (HPC Degradation)
Data Set: FD002   Train: 260   Test: 259   Conditions: SIX                  Fault Modes: ONE (HPC Degradation)
Data Set: FD003   Train: 100   Test: 100   Conditions: ONE (Sea Level)     Fault Modes: TWO (HPC + Fan Degradation)
Data Set: FD004   Train: 248   Test: 249   Conditions: SIX                  Fault Modes: TWO (HPC + Fan Degradation)
```

Key facts that shape the whole pipeline:

- **Training set**: each engine runs from healthy to failure — full run-to-failure trajectories.
- **Test set**: each engine's time series is truncated *before* failure. A separate `RUL_FD00X.txt` gives the true remaining life at the moment of truncation, one integer per test engine.
- **FD002/FD004 are harder**: they mix **6 discrete flight regimes** (different altitude/Mach/throttle combinations), so the same engine can look totally different physically from one cycle to the next depending on which regime it's in — this is the main reason those subsets have much higher RMSE (see §11 Limitations).

This is why almost every preprocessing function below has a "single-condition" and a "multi-condition" branch.

---

## 3. Tech Stack — Libraries and What Each Is For

| Library | Version | Role in this project |
|---|---|---|
| **PyTorch** (`torch`) | ≥2.1 | The model itself: `nn.LSTM`, `nn.MultiheadAttention`, autograd, optimizer (`Adam`), LR scheduler (`CosineAnnealingLR`), `Dataset`/`DataLoader`. |
| **NumPy** | ≥1.24 | Numerical arrays underlying almost every non-tensor computation (windowing, metrics, MC Dropout aggregation). |
| **Pandas** | ≥2.0 | All tabular data handling — loading raw CMAPSS text files, groupby-per-engine operations, EWMA (`.ewm()`), CSV/pickle I/O. |
| **scikit-learn** | ≥1.3 | `StandardScaler` (z-score normalization) and `KMeans` (operating-regime clustering). |
| **SciPy** | ≥1.11 | `scipy.stats.spearmanr` — Spearman rank correlation for feature selection. |
| **PyYAML** | ≥6.0 | Parses `config.yaml`, the single source of truth for all hyperparameters. |
| **Streamlit** | ≥1.28 | The interactive dashboard (`app/streamlit_app.py`) — widgets, caching (`st.cache_data`, `st.cache_resource`), layout. |
| **Matplotlib** | ≥3.7 | All plotting in the dashboard (RUL curves, sensor subplots). |
| **Seaborn** | ≥0.13 | The attention heatmap (`sns.heatmap`). |
| **Plotly** | ≥5.17 | Listed as a dependency (available for interactive plots) though the current dashboard code uses Matplotlib/Seaborn exclusively. |
| **tqdm** | ≥4.66 | Progress bar during training epochs. |

---

## 4. Repository Map

```
Deep Learning/
├── config.yaml                   # All hyperparameters — single source of truth
├── requirements.txt
├── train.py                      # Top-level CLI entry point for training
├── data/
│   ├── raw/                      # Original CMAPSS .txt files (not committed to git)
│   └── processed/                # Pickled DataFrames + JSON stats (generated)
├── src/
│   ├── data/
│   │   ├── preprocess.py         # RUL targets, feature selection, EWMA, normalization
│   │   └── dataset.py            # Sliding-window PyTorch Dataset + DataLoader factory
│   ├── models/
│   │   ├── attention.py          # MultiHeadSelfAttention wrapper module
│   │   └── lstm_attention.py     # Full model: LSTM → Attention → GAP → FC head
│   ├── train.py                  # Trainer class: training loop, LR schedule, checkpointing
│   ├── evaluate.py                # RMSE + NASA asymmetric scoring metrics
│   └── uncertainty.py             # MC Dropout inference + confidence intervals
├── app/
│   ├── streamlit_app.py          # Dashboard entry point (3 tabs)
│   ├── utils.py                  # Cached model/data loaders for Streamlit
│   └── components/
│       ├── rul_chart.py          # RUL curve + CI band plot
│       └── attention_heatmap.py  # Attention weight heatmap
└── models/checkpoints/            # best_FD00X.pt (weights) + history_FD00X.csv (per-epoch metrics)
```

---

## 5. Configuration — `config.yaml`

Every hyperparameter in the entire pipeline is read from this single file, and every module accepts a `config: dict` rather than hardcoding values. This is the standard "config-driven experiment" pattern — it makes every run reproducible and diffable (you can `git diff` two configs to see exactly what changed between experiments).

```yaml
seed: 42

dataset:
  subset: "FD001"             # FD001 | FD002 | FD003 | FD004
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  max_rul: 125                # Piecewise RUL plateau cap (cycles)
  window_size: 30             # Sliding window length (timesteps)
  step_size: 1                # Window stride for training
  val_fraction: 0.2           # Fraction of training engine units held out for validation

preprocessing:
  ewma_alpha: 0.1             # EWMA smoothing factor (lower = more smoothing)
  n_features: 14              # Sensors to retain after monotonic degradation filtering

model:
  lstm_hidden_size: 128
  lstm_num_layers: 2
  lstm_dropout: 0.3           # Applied between LSTM layers; also used for MC Dropout in FC head
  attention_heads: 4
  attention_dropout: 0.1
  fc_hidden_size: 64
  mc_dropout_samples: 50      # Forward passes for uncertainty estimation

training:
  batch_size: 256
  epochs: 100
  lr: 0.001
  weight_decay: 1.0e-4
  T_max: 100                  # CosineAnnealingLR period (equals epochs)
  eta_min: 1.0e-6
  checkpoint_dir: "models/checkpoints"

evaluation:
  target_rmse_fd001: 14.3
  target_nasa_fd001: 287.0
```

Notes on specific values:
- `max_rul: 125` — caps the training target (explained in depth in §6.2).
- `window_size: 30` — the model only ever sees the last 30 cycles of sensor history per prediction; this is both the training window length and the test-time terminal window length.
- `val_fraction: 0.2` — validation split is done **by engine unit**, not by row, to avoid leaking a given engine's later cycles into validation while its earlier cycles are in train (this would be a severe temporal leak).
- `T_max: 100` equals `epochs` so the cosine schedule completes exactly one half-cycle of decay over the full training run (see §8).

---

## 6. Preprocessing Pipeline — `src/data/preprocess.py`

This is the most algorithmically dense file. It turns raw, noisy, multi-regime sensor logs into clean, normalized, model-ready DataFrames. Run standalone via `python -m src.data.preprocess --config config.yaml --subset FD001`, but normally invoked automatically by `train.py` if processed files don't already exist.

### 6.1 Loading raw files

```python
COL_NAMES = ["unit_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]

def load_raw(filepath: str) -> pd.DataFrame:
    """Load a CMAPSS .txt file (space-delimited, no header)."""
    df = pd.read_csv(filepath, sep=r"\s+", header=None, names=COL_NAMES)
    return df.astype({col: float for col in SENSOR_COLS})


def load_rul_file(filepath: str) -> np.ndarray:
    """Load RUL_FD00X.txt — one RUL value per test engine, at last observed cycle."""
    return pd.read_csv(filepath, header=None, names=["rul"])["rul"].values
```

`sep=r"\s+"` is a regex separator that collapses runs of whitespace — necessary because the CMAPSS text files use variable numbers of spaces between columns, not a fixed delimiter like a comma.

### 6.2 RUL target construction — the "piecewise linear" trick

This is one of the most important modeling decisions in the whole project.

```python
def add_rul_target(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    """
    Add piecewise-linear RUL column.

    Engines in early healthy life have constant max_rul (flat plateau).
    After the plateau the RUL decreases linearly to 0 at the last observed cycle.
    """
    df = df.copy()
    max_cycles = df.groupby("unit_id")["cycle"].transform("max")
    df["rul"] = (max_cycles - df["cycle"]).clip(upper=max_rul)
    return df
```

For the **training set**, every engine runs all the way to failure, so `max_cycles` for a given engine *is* the failure cycle. The raw RUL at any row is simply `cycles remaining = max_cycles - cycle`. Without modification, this would range from e.g. 300 down to 0 for a long-lived engine — but sensor readings in the first ~150 cycles of a healthy engine are statistically indistinguishable (there's no degradation signal yet, only noise). If the model were asked to regress the raw, unbounded RUL, it would effectively be forced to guess arbitrary large numbers for healthy engines using **no informative signal**, which destabilizes training and wastes model capacity.

The fix, standard in CMAPSS literature (introduced by Heimes 2008 and widely adopted since): **clip the target at `max_rul=125`.** So the target looks like:

```
RUL
125 |‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾╲
    |                     ╲
    |                       ╲
    |                         ╲
  0 |___________________________╲___
    0                          cycle (failure)
```

Flat plateau while "healthy", linear ramp down once degradation is assumed to have started. This turns an unbounded regression problem into a bounded, more learnable one, and matches the intuition that "healthy" is a single class-like state rather than a spectrum of infinite meaning.

For the **test set**, engines are truncated before failure, so `max_cycles` isn't the failure cycle — the true RUL at truncation is given externally in `RUL_FD00X.txt`. That's handled by a separate function:

```python
def add_test_rul(df: pd.DataFrame, rul_values: np.ndarray) -> pd.DataFrame:
    """
    Assign ground-truth RUL to test set.

    Each engine unit's last cycle gets the value from RUL_FD00X.txt.
    Earlier cycles are reconstructed by adding back elapsed cycles from the end.
    """
    df = df.copy()
    rul_col = []
    for uid, group in df.groupby("unit_id", sort=True):
        idx = int(uid) - 1  # unit_id is 1-indexed
        final_rul = rul_values[idx]
        n_cycles = len(group)
        # RUL decreases by 1 each cycle toward the final value
        unit_rul = np.arange(n_cycles - 1, -1, -1) + final_rul
        rul_col.extend(unit_rul.tolist())
    df["rul"] = rul_col
    return df
```

For each test engine, the last row's RUL is exactly the ground-truth value from the RUL file; every earlier row's RUL is that value plus however many cycles remain until the last observed row (since RUL decreases by exactly 1 per elapsed cycle). Note: this function does **not** apply the plateau clip — the plateau clipping is only meaningful for the *training* target definition, and the test RUL is used purely as ground truth for evaluation, so it's left as the true unclipped trajectory reconstruction. (In practice the interesting comparison point is always the final cycle, which matches the RUL file exactly regardless of clipping.)

### 6.3 Feature selection — Spearman rank correlation

Of the 21 raw sensors, several are physically constant (they don't respond to degradation at all — e.g., s1, s5, s10, s16, s18, s19 are flat lines in CMAPSS by design) and would only add noise/dead weight to the model. The code automatically detects and drops these, keeping only the top `n_features` (14 by default) most degradation-informative sensors:

```python
def select_monotonic_features(
    train_df: pd.DataFrame,
    n_features: int = 14,
) -> list[str]:
    """
    Return the n_features sensor columns most correlated with RUL degradation.

    Spearman rank correlation is used because sensor-RUL relationships are
    often monotonic but not necessarily linear.
    """
    correlations: dict[str, float] = {}
    for col in SENSOR_COLS:
        rho, _ = stats.spearmanr(train_df[col], train_df["rul"])
        correlations[col] = abs(rho) if not np.isnan(rho) else 0.0

    ranked = sorted(correlations, key=correlations.__getitem__, reverse=True)
    selected = ranked[:n_features]
    print(f"Selected {n_features} features (Spearman |rho|):")
    for col in selected:
        print(f"  {col}: {correlations[col]:.4f}")
    return selected
```

**Why Spearman, not Pearson?** Pearson correlation measures *linear* association. Spearman correlation (`scipy.stats.spearmanr`) instead ranks both variables and computes the Pearson correlation of the ranks — this captures any **monotonic** relationship (linear or curved) between a sensor and RUL. Sensor degradation in turbofan engines is typically monotonic (a temperature climbs steadily as a part wears) but not necessarily a straight line, so Spearman is the more appropriate and more standard choice in this literature.

A constant sensor (e.g., s1 in FD001, which literally never changes value) produces `rho = NaN` (no variance means correlation is undefined) — the `if not np.isnan(rho) else 0.0` guard converts that into a score of zero so it's naturally excluded by the ranking, without needing a separate "is this sensor constant?" check.

This selection is fit **only on the training set** (never on test), which prevents any information leakage from the test distribution into which features are chosen.

### 6.4 EWMA smoothing

```python
def apply_ewma(
    df: pd.DataFrame,
    feature_cols: list[str],
    alpha: float = 0.1,
) -> pd.DataFrame:
    """
    Apply EWMA smoothing per unit per sensor column.

    Grouped by unit_id so smoothing never bleeds across engine boundaries.
    alpha controls the decay: lower alpha = heavier smoothing.
    """
    df = df.copy()
    smoothed_parts = []
    for _, group in df.groupby("unit_id", sort=False):
        group = group.copy()
        group[feature_cols] = (
            group[feature_cols].ewm(alpha=alpha, adjust=False).mean()
        )
        smoothed_parts.append(group)
    return pd.concat(smoothed_parts).sort_index()
```

**Exponentially Weighted Moving Average** is a classic time-series smoothing recurrence:

```
y_t = alpha * x_t + (1 - alpha) * y_{t-1}
```

With `alpha=0.1`, each smoothed value is 10% "new observation" and 90% "smoothed history" — this heavily suppresses high-frequency sensor noise while preserving the low-frequency degradation trend that the model actually needs to learn from. Pandas' `.ewm(alpha=..., adjust=False).mean()` implements exactly this recurrence (the `adjust=False` flag selects the recursive form rather than the weighted-average-of-all-history form, which matters for getting the exact recurrence above rather than a bias-corrected variant).

Grouping by `unit_id` before applying `.ewm()` is critical: without it, pandas would smooth straight across the boundary between engine #1's last cycle and engine #2's first cycle, corrupting both.

### 6.5 Operating-condition detection

```python
def _detect_n_conditions(train_df: pd.DataFrame) -> int:
    """
    Detect the number of discrete operating conditions in the training set.

    CMAPSS structure:
      FD001 / FD003 — 1 flight regime:  op1 (altitude) stays near 0 ft (±noise)
      FD002 / FD004 — 6 flight regimes: op1 spans 0–25 000 ft

    A 100-foot range threshold cleanly separates the two cases; we then fix
    k=6 for multi-condition subsets rather than trying to detect 6 from data
    (K-means elbow fires early at k=3 because altitude groups dominate).
    """
    # FD001/FD003: op1 ≈ 0 ± 0.01 (noise only)  → range < 1
    # FD002/FD004: op1 ∈ {0, 10, 20, 25, 35, 42} → range ≈ 42
    op1_range = train_df["op1"].max() - train_df["op1"].min()
    return 6 if op1_range > 1.0 else 1
```

This is a simple, robust heuristic rather than a general-purpose clustering-count detector: since it's already known from the CMAPSS problem definition that there are either 1 or 6 regimes, the code just checks whether `op1` (altitude) spans a wide range or stays essentially flat. The comment explains why they didn't try to auto-detect `k` via a K-means elbow method — it under-counts (finds 3 instead of 6) because some regime pairs are close together in (op1, op2, op3) space and the elbow heuristic merges them.

### 6.6 Normalization — two branches

**Branch A — single condition (FD001/FD003): global z-score**

```python
def fit_zscore(
    train_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict:
    """Global z-score (FD001/FD003 — single operating condition)."""
    mean = train_df[feature_cols].mean()
    std = train_df[feature_cols].std().replace(0.0, 1.0)
    return {
        "mode": "global",
        "columns": feature_cols,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
```

Standard z-score: `x_norm = (x - mean) / std`, computed once across the entire training set, stored as plain JSON (`mean`/`std` lists) so it can be reapplied identically to validation/test data without ever peeking at their statistics. `.replace(0.0, 1.0)` guards against any (degenerate) zero-variance column producing a divide-by-zero.

**Branch B — multi-condition (FD002/FD004): K-means per-cluster z-score**

Since sensor readings depend heavily on which of the 6 flight regimes an engine is currently in (e.g. a high-altitude, high-throttle regime produces structurally different temperature/pressure baselines than a low-altitude one), a *single* global mean/std would blur together six different operating baselines and hide the actual degradation signal underneath regime-induced variance. So instead, this project clusters rows by operating condition and fits a separate `StandardScaler` per cluster:

```python
def fit_kmeans_zscore(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    n_clusters: int,
) -> dict:
    """
    K-means per-condition z-score (FD002/FD004 — multiple operating conditions).

    Fits K-means on standardised (op1, op2, op3) to assign each training row to
    one of n_clusters flight regimes. Fits a StandardScaler per cluster on sensor
    readings, then stores cluster centres for test-time assignment via nearest
    centroid (no refit on test data).
    """
    from sklearn.cluster import KMeans

    op = train_df[["op1", "op2", "op3"]].values.astype(float)
    op_mean = op.mean(axis=0)
    op_std = op.std(axis=0)
    op_std[op_std < 1e-8] = 1.0
    op_norm = (op - op_mean) / op_std

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = km.fit_predict(op_norm)

    per_cluster: dict[str, dict] = {}
    for c in range(n_clusters):
        mask = labels == c
        sc = StandardScaler()
        sc.fit(train_df.loc[mask, feature_cols])
        per_cluster[str(c)] = {
            "mean": sc.mean_.tolist(),
            "std": [max(s, 1e-8) for s in sc.scale_.tolist()],
        }

    global_sc = StandardScaler()
    global_sc.fit(train_df[feature_cols])

    return {
        "mode": "kmeans",
        "columns": feature_cols,
        "n_clusters": n_clusters,
        "op_mean": op_mean.tolist(),
        "op_std": op_std.tolist(),
        "centers": km.cluster_centers_.tolist(),
        "per_cluster": per_cluster,
        "global_mean": global_sc.mean_.tolist(),
        "global_std": [max(s, 1e-8) for s in global_sc.scale_.tolist()],
    }
```

Walking through the algorithm:
1. **Standardize the 3 operating settings** `(op1, op2, op3)` themselves first (`op_norm`) — this puts altitude, Mach number, and throttle on comparable scales so K-means' Euclidean distance isn't dominated by whichever variable happens to have the largest raw numeric range.
2. **Run K-Means** (`sklearn.cluster.KMeans`) with `n_clusters=6` (fixed, from §6.5) on those 3 standardized columns. `n_init=10` reruns the whole algorithm 10 times with different random centroid initializations and keeps the best (lowest inertia) result — standard practice to avoid K-means converging to a poor local optimum. `random_state=42` makes clustering fully reproducible.
3. **Fit a separate `StandardScaler` per cluster** on the *sensor* columns (not the op columns) — each regime gets its own mean/std for every one of the 14 sensors, since a temperature reading of "500" might be perfectly normal in a high-altitude regime and anomalous in a low-altitude one.
4. Also fits and stores a `global_sc` (whole-dataset scaler, unconditioned) — kept as a fallback reference, though `apply_zscore` (below) always uses the per-cluster path when `mode == "kmeans"`.

At **application time** (train/val/test alike), each row is assigned to its nearest cluster centroid and normalized with that cluster's stats — this is why cluster centers are serialized rather than refit:

```python
def apply_zscore(
    df: pd.DataFrame,
    feature_cols: list[str],
    norm_stats: dict,
) -> pd.DataFrame:
    """Apply normalisation (global or K-means per-condition) to a DataFrame."""
    df = df.copy()
    mode = norm_stats.get("mode", "global")

    if mode == "kmeans":
        import numpy as _np

        op = df[["op1", "op2", "op3"]].values.astype(float)
        op_mean = _np.array(norm_stats["op_mean"])
        op_std = _np.array(norm_stats["op_std"])
        op_norm = (op - op_mean) / op_std

        centers = _np.array(norm_stats["centers"])  # [k, 3]
        # Assign each row to nearest cluster centre (L2 distance)
        dists = _np.linalg.norm(op_norm[:, None, :] - centers[None, :, :], axis=2)
        labels = dists.argmin(axis=1)

        for c_str, stats_dict in norm_stats["per_cluster"].items():
            c = int(c_str)
            mask = labels == c
            if mask.any():
                mean = pd.Series(stats_dict["mean"], index=feature_cols)
                std = pd.Series(stats_dict["std"], index=feature_cols)
                df.loc[mask, feature_cols] = (df.loc[mask, feature_cols] - mean) / std

    else:
        mean = pd.Series(norm_stats["mean"], index=feature_cols)
        std = pd.Series(norm_stats["std"], index=feature_cols)
        df[feature_cols] = (df[feature_cols] - mean) / std

    return df
```

The nearest-centroid assignment (`_np.linalg.norm(op_norm[:, None, :] - centers[None, :, :], axis=2)`) is a vectorized pairwise-distance computation: broadcasting `[N, 1, 3]` against `[1, k, 3]` yields an `[N, k]` distance matrix in one shot (no Python loop over rows), then `argmin(axis=1)` picks each row's nearest cluster — this is effectively re-implementing `KMeans.predict()` by hand using the stored centroids, so that test-time assignment never calls `.fit()` again (fitting on test data would be a data leak).

Additionally, for multi-condition subsets, `run_pipeline` (§6.8) appends the **globally-normalized** `op1/op2/op3` columns themselves as three extra model input features — this lets the LSTM directly observe which regime it's currently in (rather than only the regime's *effect* on sensor baselines), growing feature count from 14 → 17 for FD002/FD004.

### 6.7 Train/validation split — by engine, not by row

```python
def split_train_val(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split engine units into train and validation sets."""
    unit_ids = df["unit_id"].unique()
    rng = np.random.default_rng(seed)
    n_val = max(1, int(len(unit_ids) * val_fraction))
    val_ids = set(rng.choice(unit_ids, size=n_val, replace=False).tolist())
    train_df = df[~df["unit_id"].isin(val_ids)].reset_index(drop=True)
    val_df = df[df["unit_id"].isin(val_ids)].reset_index(drop=True)
    return train_df, val_df
```

Uses NumPy's modern `Generator` API (`np.random.default_rng`, preferred over the legacy global `np.random.seed` for reproducibility guarantees) to sample **whole engine IDs** without replacement into the validation set. Splitting by engine (rather than randomly shuffling individual rows) is essential — since consecutive cycles of the same engine are highly correlated (sliding windows overlap by up to 29 of 30 timesteps), a row-level split would leak near-duplicate windows between train and validation, producing a falsely optimistic validation score.

### 6.8 The orchestrator — `run_pipeline`

```python
def run_pipeline(config: dict) -> dict:
    ds_cfg = config["dataset"]
    pre_cfg = config["preprocessing"]

    subset = ds_cfg["subset"]
    raw_dir = ds_cfg["raw_dir"]
    processed_dir = ds_cfg["processed_dir"]
    max_rul = ds_cfg["max_rul"]
    val_fraction = ds_cfg["val_fraction"]
    seed = config.get("seed", 42)
    n_features = pre_cfg["n_features"]
    ewma_alpha = pre_cfg["ewma_alpha"]

    os.makedirs(processed_dir, exist_ok=True)

    # ── Load raw files ────────────────────────────────────────────────────
    train_raw = load_raw(os.path.join(raw_dir, f"train_{subset}.txt"))
    test_raw = load_raw(os.path.join(raw_dir, f"test_{subset}.txt"))
    rul_values = load_rul_file(os.path.join(raw_dir, f"RUL_{subset}.txt"))

    # ── RUL targets ───────────────────────────────────────────────────────
    train_raw = add_rul_target(train_raw, max_rul=max_rul)
    test_raw = add_test_rul(test_raw, rul_values)

    # ── Feature selection (on full training set before val split) ─────────
    feature_cols = select_monotonic_features(train_raw, n_features=n_features)

    # ── EWMA smoothing ────────────────────────────────────────────────────
    train_smooth = apply_ewma(train_raw, feature_cols, alpha=ewma_alpha)
    test_smooth = apply_ewma(test_raw, feature_cols, alpha=ewma_alpha)

    # ── Normalisation — auto-select global vs K-means per-condition ──────
    n_conditions = _detect_n_conditions(train_smooth)

    if n_conditions > 1:
        norm_stats = fit_kmeans_zscore(train_smooth, feature_cols, n_clusters=n_conditions)

        # Globally normalise op1/op2/op3 and append as explicit regime features.
        op_cols = ["op1", "op2", "op3"]
        op_mean = train_smooth[op_cols].mean()
        op_std = train_smooth[op_cols].std().replace(0.0, 1.0)
        norm_stats["op_feature_stats"] = {"mean": op_mean.tolist(), "std": op_std.tolist()}

        train_norm = apply_zscore(train_smooth, feature_cols, norm_stats)
        test_norm = apply_zscore(test_smooth, feature_cols, norm_stats)

        for df_src, df_dst in [(train_smooth, train_norm), (test_smooth, test_norm)]:
            df_dst[op_cols] = (df_src[op_cols] - op_mean) / op_std

        feature_cols = feature_cols + op_cols
    else:
        norm_stats = fit_zscore(train_smooth, feature_cols)
        train_norm = apply_zscore(train_smooth, feature_cols, norm_stats)
        test_norm = apply_zscore(test_smooth, feature_cols, norm_stats)

    # ── Train / val split ─────────────────────────────────────────────────
    train_df, val_df = split_train_val(train_norm, val_fraction=val_fraction, seed=seed)

    # ── Serialise ─────────────────────────────────────────────────────────
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_norm)]:
        out_path = os.path.join(processed_dir, f"{subset}_{split_name}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(split_df, f)

    stats_path = os.path.join(processed_dir, f"{subset}_norm_stats.json")
    with open(stats_path, "w") as f:
        json.dump({**norm_stats, "feature_cols": feature_cols}, f, indent=2)

    feat_path = os.path.join(processed_dir, f"{subset}_features.json")
    with open(feat_path, "w") as f:
        json.dump(feature_cols, f)

    return {"train": train_df, "val": val_df, "test": test_norm,
            "feature_cols": feature_cols, "norm_stats": norm_stats}
```

This is the pipeline glue, executed in strict order: **load → RUL target → feature selection → EWMA → normalize → split → serialize.** The order matters:
- Feature selection happens **before** EWMA/normalization because it's based on raw Spearman correlation with the RUL target, computed on the whole training set.
- Normalization stats are fit **before** the train/val split (on `train_norm`'s parent, `train_smooth`, i.e. all 100/260/etc. engines) rather than after — meaning the validation engines' data does inform the normalization statistics. This is a deliberate, common simplification in the CMAPSS literature (the "true" test set is fully held out and never touched during fitting; the internal val split is just for early stopping) — the comments in the code don't flag this as a leak risk because it's a fairly standard and low-impact choice, but it's worth knowing this is *not* leak-free in the strictest sense against the internal validation split, only against the true test set.
- Outputs are three pickled DataFrames (`{subset}_train.pkl`, `_val.pkl`, `_test.pkl`) plus two JSON sidecar files: `{subset}_norm_stats.json` (everything needed to reproduce normalization later, e.g. from the Streamlit app) and `{subset}_features.json` (just the list of feature column names/order — needed because `n_features` varies, 14 vs 17, and the model's input layer size depends on it).

---

## 7. Dataset & DataLoader — `src/data/dataset.py`

### 7.1 Sliding-window `Dataset`

```python
class CMAPSSDataset(Dataset):
    """
    Converts a preprocessed CMAPSS DataFrame into (window, RUL) pairs.

    Each window has shape [window_size, n_features].
    The RUL label is the value at the *last* timestep of the window.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        window_size: int = 30,
        step_size: int = 1,
        mode: str = "train",  # "train" | "val" | "test"
    ) -> None:
        self.windows: list[np.ndarray] = []
        self.labels: list[float] = []

        for _, group in df.groupby("unit_id", sort=True):
            data = group[feature_cols].values.astype(np.float32)
            rul = group["rul"].values.astype(np.float32)
            n = len(data)

            if mode == "test":
                # Single terminal window per engine
                if n >= window_size:
                    self.windows.append(data[-window_size:])
                    self.labels.append(float(rul[-1]))
                else:
                    # Pad with zeros on the left if engine has fewer cycles than window_size
                    pad = np.zeros((window_size - n, data.shape[1]), dtype=np.float32)
                    self.windows.append(np.vstack([pad, data]))
                    self.labels.append(float(rul[-1]))
            else:
                # All valid overlapping windows
                for start in range(0, n - window_size + 1, step_size):
                    end = start + window_size
                    self.windows.append(data[start:end])
                    self.labels.append(float(rul[end - 1]))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.windows[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y
```

This subclasses PyTorch's `Dataset` and does **all windowing up front in `__init__`**, storing every window as a plain Python list of NumPy arrays (materializing all windows in memory rather than computing them lazily in `__getitem__`) — simple and fast for a dataset this size (tens of thousands of 30×14 float32 windows, a few hundred MB at most).

Two distinct windowing strategies:
- **Train/val (`mode != "test"`)**: a fully overlapping sliding window with stride `step_size=1` — for an engine with `n` cycles, this produces `n - window_size + 1` overlapping windows, each paired with the RUL value at its *last* timestep (`rul[end - 1]`). This massively oversamples data (a 200-cycle engine yields 171 training windows) which is standard for CMAPSS and works because consecutive windows differ by only one timestep, giving the model many "nearby" examples of how RUL should evolve.
- **Test (`mode == "test"`)**: exactly **one window per engine** — the last `window_size` cycles — because that's what the actual CMAPSS competition protocol provides (test trajectories are truncated arbitrarily before failure, and you must predict RUL from whatever the last data is, however short). If an engine has fewer than 30 recorded cycles, the window is **left-zero-padded** rather than dropped, so short trajectories can still produce a prediction (the model effectively sees "no signal" for the padded early portion).

`__getitem__` just converts the precomputed NumPy window/label to `torch.Tensor` — window `x` keeps its default float32 dtype from `torch.from_numpy`, label `y` is explicitly cast to `torch.float32` via `torch.tensor(..., dtype=torch.float32)`.

### 7.2 `make_dataloaders` factory

```python
def make_dataloaders(config: dict) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    ds_cfg = config["dataset"]
    subset = ds_cfg["subset"]
    processed_dir = ds_cfg["processed_dir"]
    window_size = ds_cfg["window_size"]
    step_size = ds_cfg["step_size"]
    batch_size = config["training"]["batch_size"]

    feat_path = os.path.join(processed_dir, f"{subset}_features.json")
    with open(feat_path) as f:
        feature_cols = json.load(f)

    def _load_pkl(split: str) -> pd.DataFrame:
        path = os.path.join(processed_dir, f"{subset}_{split}.pkl")
        with open(path, "rb") as f:
            return pickle.load(f)

    train_df = _load_pkl("train")
    val_df = _load_pkl("val")
    test_df = _load_pkl("test")

    train_ds = CMAPSSDataset(train_df, feature_cols, window_size, step_size, mode="train")
    val_ds = CMAPSSDataset(val_df, feature_cols, window_size, step_size, mode="val")
    test_ds = CMAPSSDataset(test_df, feature_cols, window_size, step_size, mode="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, feature_cols
```

Loads the three pickled DataFrames + the feature-column JSON produced by `run_pipeline`, wraps each split in `CMAPSSDataset`, and wraps those in `torch.utils.data.DataLoader`. Only the training loader shuffles (`shuffle=True`) — standard practice, since shuffling training batches prevents the optimizer from seeing engines in a fixed order every epoch, while validation/test order doesn't matter for correctness and is kept fixed for reproducible reporting. `num_workers=0` means data loading happens synchronously on the main process (no multiprocessing workers) — reasonable here since the dataset is already fully materialized in memory, so there's no expensive per-item disk I/O or transform to parallelize.

---

## 8. Model Architecture — `src/models/attention.py` + `src/models/lstm_attention.py`

### 8.1 High-level architecture

```
Input [B, 30, 14 or 17]
    ↓
Stacked LSTM  (2 layers, hidden=128, dropout=0.3 between layers)
    ↓
Multi-Head Self-Attention  (4 heads, embed_dim=128)
    ↓
Global Average Pooling  (mean over the 30 timesteps)
    ↓
FC head: Linear(128→64) → ReLU → Dropout(0.3) → Linear(64→1)
    ↓
Scalar RUL prediction
```

**280,193 trainable parameters** total (per README).

### 8.2 The LSTM stage

An LSTM (Long Short-Term Memory) is a recurrent neural network cell designed to model sequences while mitigating the vanishing-gradient problem of vanilla RNNs. At each timestep `t`, given input `x_t` and previous hidden/cell state `(h_{t-1}, c_{t-1})`, it computes:

```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)      # forget gate
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)      # input gate
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)      # output gate
g_t = tanh(W_g · [h_{t-1}, x_t] + b_g)   # candidate cell state
c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t           # new cell state
h_t = o_t ⊙ tanh(c_t)                     # new hidden state
```

The forget/input/output gates (all sigmoid-bounded to [0,1]) let the network learn to selectively retain or discard information across long sequences — this is what makes LSTMs good at modeling gradual degradation trends across 30 timesteps without the signal decaying or exploding, unlike a plain RNN.

This project uses **2 stacked LSTM layers** with **128 hidden units** each, and **dropout=0.3 between layers** (PyTorch's `nn.LSTM` applies dropout to the output of each layer except the last, when `num_layers > 1`). Stacking layers lets the second LSTM learn higher-level temporal abstractions over the first layer's hidden-state sequence, rather than raw sensor values.

### 8.3 The Multi-Head Self-Attention stage — `attention.py`

```python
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
```

This is a thin wrapper around PyTorch's built-in `nn.MultiheadAttention`, called in **self-attention** mode: query, key, and value are all the same tensor `x` (the LSTM's output sequence). Scaled dot-product attention, per head, computes:

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

where `d_k = embed_dim / num_heads` is the per-head dimension (128 / 4 = 32 here). Intuitively: for every timestep (query), it computes a similarity score against every other timestep (key), softmax-normalizes those scores into attention weights, then takes a weighted sum of the corresponding values. This lets the model directly relate *any* pair of timesteps in the 30-cycle window — e.g., timestep 30 (the most recent) can attend directly back to timestep 3 if that's where a relevant trend began — something a pure LSTM must instead propagate step-by-step through its hidden state, which can dilute long-range dependencies.

With **4 heads**, the attention mechanism learns 4 independent sets of Q/K/V projections in parallel, each free to specialize in different types of temporal relationships (e.g., one head might focus on very local/recent patterns, another on long-range trend). Their outputs are concatenated and linearly projected back to `embed_dim=128`.

**The important implementation detail**: `average_attn_weights=False`. By default, `nn.MultiheadAttention` averages attention weights across heads before returning them (giving a single `[B, seq_len, seq_len]` matrix), which is fine for training but throws away exactly the "which head looked at what" information the Streamlit dashboard's Attention Heatmap tab needs (users can pick a specific head to inspect). Setting this flag `False` (available since PyTorch ≥1.12) instead returns the full `[B, num_heads, seq_len, seq_len]` tensor, preserved per-head. `need_weights=True` is required for the weights to be computed and returned at all (during training you'd normally leave this `False` for a small speed gain, since gradients don't need it, but here it's always on because both training and the dashboard depend on the same code path).

### 8.4 The full model — `lstm_attention.py`

```python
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
```

Walking through `forward`:
1. `x` (shape `[B, 30, n_features]`) passes through the stacked LSTM. `batch_first=True` means the batch dimension comes first in all tensors (PyTorch's LSTM defaults to `[seq_len, B, features]` otherwise — `batch_first` makes shapes match every other layer in the model and is the more intuitive convention). Only `lstm_out` (the full per-timestep output sequence, `[B, 30, 128]`) is kept; the final `(h_n, c_n)` tuple is discarded (`_`) because attention needs the whole sequence, not just the last hidden state.
2. `lstm_out` is fed into self-attention as Q=K=V, producing `attn_out` (`[B, 30, 128]`, same shape — attention here is a *sequence-to-sequence* refinement, not a dimensionality change) plus the per-head weights, which are cached in `self._last_attn_weights` (detached from the autograd graph, since they're only used for visualization, never for a loss).
3. **Global Average Pooling**: `attn_out.mean(dim=1)` averages over the 30 timesteps, collapsing `[B, 30, 128]` → `[B, 128]`. This is a deliberately simple pooling choice (versus, say, taking only the last timestep, or a learned attention-pooling) — it treats every (attention-refined) timestep as equally informative for the final health-state estimate, relying on the LSTM+attention stack upstream to have already concentrated the relevant signal appropriately.
4. Dropout is applied to the pooled vector, then the **FC head**: `Linear(128→64) → ReLU → Dropout(0.3) → Linear(64→1)` produces the final scalar RUL.

`enable_mc_dropout()` is the key to the uncertainty-quantification feature (§10): it calls `self.eval()` first (which normally disables *all* dropout and switches BatchNorm-type layers to inference mode — there's no BatchNorm here, but the LSTM's own internal dropout-between-layers also respects `.eval()`/`.train()` and gets disabled), then iterates `self.modules()` and manually flips every `nn.Dropout` submodule back to `.train()` mode. Because `nn.LSTM`'s inter-layer dropout is implemented internally (not as a separate `nn.Dropout` submodule you can address individually), it stays off — only the two *explicit* `nn.Dropout` layers (the standalone `self.dropout` after pooling, and the one inside `self.fc`) get re-activated. This is a deliberate design choice explained in the docstring: injecting stochastic noise into the LSTM's recurrent hidden states would corrupt the sequence modeling itself (compounding noise across 30 timesteps), whereas injecting it only at the FC head gives clean, independent stochastic *samples of the final prediction* — exactly what's needed for MC Dropout's confidence-interval math.

### 8.5 Why `**kwargs` in `__init__`

`config["model"]` in `config.yaml` includes `mc_dropout_samples: 50`, which is *not* a constructor argument the model itself needs (it's consumed later by `src/uncertainty.py`). Rather than manually stripping unrelated keys before instantiating the model (`LSTMAttentionModel(n_features=n_features, **config["model"])` in `train.py`), the constructor just accepts and silently discards any extra keyword arguments via `**kwargs`. This keeps `config["model"]` a single flat dict shared by both the model and the uncertainty module without either needing to know about the other's specific keys.

---

## 9. Training — `train.py` (entry point) + `src/train.py` (Trainer class)

### 9.1 Top-level entry point — `train.py`

```python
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
```

This is a real, specific Windows/CUDA compatibility fix, not boilerplate: on some Windows setups, both NumPy/SciPy (linked against Intel MKL) and PyTorch (linked against its own OpenMP/MKL runtime) try to initialize their own thread pools, and if PyTorch initializes first, the two runtimes can collide and cause a hard native crash (`STATUS_ACCESS_VIOLATION`) rather than a catchable Python exception. Forcing all relevant thread pools down to a single thread *before anything imports numpy or torch*, plus importing `numpy`/`pandas` explicitly before `torch`, sidesteps the race entirely. This is exactly the kind of fix you only add after hitting the crash, and it's worth preserving carefully if this file is ever refactored (e.g. don't reorder the imports).

```python
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

Seeds every RNG the pipeline touches (Python's own `random`, NumPy, and Torch's CPU and all-GPU generators), plus forces cuDNN into deterministic mode (`deterministic=True`, `benchmark=False`) — cuDNN normally auto-tunes convolution/RNN algorithms based on runtime benchmarking, which is faster but not bit-reproducible; disabling that trades a little speed for exact run-to-run reproducibility, important when tuning hyperparameters and needing to trust that a metric change came from the change you made, not from randomness.

```python
def processed_files_exist(config: dict) -> bool:
    ds = config["dataset"]
    subset = ds["subset"]
    processed_dir = ds["processed_dir"]
    required = [
        f"{subset}_train.pkl", f"{subset}_val.pkl", f"{subset}_test.pkl",
        f"{subset}_features.json", f"{subset}_norm_stats.json",
    ]
    return all(os.path.exists(os.path.join(processed_dir, f)) for f in required)
```

A simple cache check — avoids re-running the (moderately expensive) preprocessing pipeline every time `train.py` is invoked, unless the caller explicitly passes `--force-preprocess` or a required file is missing.

```python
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
        print(f"Processed files found for {subset}, skipping preprocessing.")

    # ── DataLoaders ───────────────────────────────────────────────────────
    from src.data.dataset import make_dataloaders
    train_loader, val_loader, test_loader, feature_cols = make_dataloaders(config)
    n_features = len(feature_cols)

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
    history_path = os.path.join(config["training"]["checkpoint_dir"], f"history_{config['dataset']['subset']}.csv")
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    # ── Evaluate best checkpoint on test set ──────────────────────────────
    subset = config["dataset"]["subset"]
    ckpt_path = os.path.join(config["training"]["checkpoint_dir"], f"best_{subset}.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    results = evaluator.evaluate(model, test_loader, device)
    evaluator.print_report(results, split="Test")
```

Notice all the heavy imports (`src.data.preprocess`, `src.data.dataset`, `src.models.lstm_attention`, `src.evaluate`, `src.train`) happen **inside `main()`, not at module top-level**. This is deliberate: it means `argparse`/config loading fails fast (before ever importing torch or any heavy submodule) if the CLI args or config file are malformed — a minor but sensible defensive-coding choice for a CLI script.

The overall flow is exactly what the module docstring promises: load config → seed → preprocess (if needed) → build loaders → build model → train → save history CSV → **reload the best checkpoint from disk** (not just keep the in-memory model, which may have kept training past its best epoch due to early-stopping patience) → final test-set evaluation + report.

`torch.device("cuda" if torch.cuda.is_available() else "cpu")` is PyTorch's standard device-selection idiom — GPU used automatically when present, CPU fallback otherwise.

### 9.2 The `Trainer` class — `src/train.py`

```python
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
```

- **Loss function**: `nn.MSELoss()` — mean squared error between predicted and true RUL. Standard for regression; penalizes larger errors quadratically.
- **Optimizer**: `Adam` with `lr=1e-3` and `weight_decay=1e-4`. Adam maintains per-parameter adaptive learning rates using running estimates of first and second moments of the gradients (`m_t`, `v_t`):
  ```
  m_t = β1·m_{t-1} + (1-β1)·g_t
  v_t = β2·v_{t-1} + (1-β2)·g_t²
  θ_t = θ_{t-1} - lr · m̂_t / (√v̂_t + ε)
  ```
  `weight_decay=1e-4` adds L2 regularization (in PyTorch's `Adam`, this is applied as a direct weight-shrinkage term added to the gradient before the moment updates — technically not "decoupled" weight decay like `AdamW`, but the classic L2-via-gradient formulation), discouraging overly large weights and reducing overfitting.
- **LR Scheduler**: `CosineAnnealingLR` decays the learning rate along a cosine curve from `lr` down to `eta_min` over `T_max` epochs:
  ```
  lr_t = eta_min + (lr_0 - eta_min) · (1 + cos(π · t / T_max)) / 2
  ```
  This produces a smooth, slowing decay (fast at first, flattening out near the end) rather than a fixed step schedule, which tends to help the model settle into a good minimum in the later epochs without abrupt LR drops. Since `T_max` is set equal to total `epochs` (in `config.yaml` and re-synced in `train.py` if `--epochs` is overridden), the LR reaches `eta_min` almost exactly when training ends (or when early stopping fires early — in which case the schedule simply hasn't finished its full half-cosine yet).
- Gradient clipping (below) plus this schedule together stabilize what would otherwise be a fairly aggressive `lr=1e-3` for an LSTM.

```python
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
```

Standard PyTorch training-step loop: `.train()` mode (activates dropout), move batch to device, zero gradients, forward pass, `squeeze(-1)` to drop the model's trailing singleton dimension (`[B, 1]` → `[B]`, matching the label shape `[B]`), compute MSE loss, backpropagate, **clip the gradient norm to 1.0** (`nn.utils.clip_grad_norm_`) — this rescales the entire gradient vector if its L2 norm exceeds 1.0, a standard safeguard against exploding gradients in RNNs, where long backprop-through-time chains can occasionally produce very large gradient spikes — then step the optimizer. `total_loss` accumulates `loss.item() * len(y)` (loss-per-batch times batch size) so that the final `/ len(dataset)` gives a properly size-weighted average even if the last batch is smaller than `batch_size`.

```python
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
                    f"NASA: {val_results['nasa_score']:.1f} | LR: {current_lr:.2e}"
                )

            if callback:
                callback(epoch, record)

            if epochs_no_improve >= patience:
                tqdm.write(f"\n  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

        print(f"\nBest val RMSE: {self.best_val_rmse:.4f}")
        return self.history
```

Per-epoch loop, wrapped in `tqdm` for a live progress bar. Each epoch: train one pass, evaluate on validation, step the LR scheduler, record metrics into `self.history` (later dumped to `history_{subset}.csv` by `train.py`).

**Checkpointing**: whenever validation RMSE improves, the model's `state_dict()` (all learnable weights/biases, not the whole model object — the standard, portable PyTorch save format) is written to `models/checkpoints/best_{subset}.pt`, **overwriting** the previous best. This means the checkpoint file always holds the single best-validation-RMSE snapshot across the whole run, regardless of what happens afterward.

**Early stopping**: `epochs_no_improve` increments every epoch validation RMSE fails to beat the running best, and resets to 0 on any improvement. Once it reaches `patience=30` (default, matching `config.yaml`'s discussion in the README), training stops early — this avoids wasting compute on further epochs once the model has clearly plateaued or started overfitting, while `T_max` in the cosine schedule is still based on the *full* configured epoch count (so if early stopping fires at epoch 60 of a 100-epoch budget, the LR schedule simply never got to finish its final decay — a minor asymmetry worth knowing about, but harmless since the *best* checkpoint by validation RMSE is what actually gets deployed, not the final-epoch weights).

The optional `callback` parameter is unused by the CLI entry point but gives any external caller (e.g. a notebook, or a hypothetical live-training UI) a hook to be notified every epoch with `(epoch, record)`.

---

## 10. Evaluation Metrics — `src/evaluate.py`

```python
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    d = y_pred - y_true
    scores = np.where(d < 0, np.expm1(-d / 13.0), np.expm1(d / 10.0))
    return float(np.sum(scores))
```

**RMSE** is the plain, symmetric metric: root-mean-square error in cycles, directly interpretable ("on average, predictions are off by X cycles").

**NASA asymmetric score** is the official scoring function from the original CMAPSS/PHM08 competition, and it is deliberately *asymmetric*: define `d = predicted - true`.
- If `d < 0` (the model predicted **less** RUL than reality — an "early"/conservative prediction, i.e., predicting failure sooner than it actually happens): penalty is `exp(-d/13) - 1`, a relatively mild exponential.
- If `d ≥ 0` (the model predicted **more** RUL than reality — a "late"/optimistic prediction, i.e., saying the engine has more life left than it truly does): penalty is `exp(d/10) - 1`, a *steeper* exponential (smaller denominator, 10 vs 13, means the exponential grows faster for the same `|d|`).

The rationale (explicitly stated in both the module docstring and the README): in real maintenance scheduling, a **false "engine is fine"** signal (predicting too much RUL) is far more dangerous — it can lead to an unscheduled catastrophic failure — than a **false alarm** (predicting too little RUL), which merely causes an engine to be serviced a bit earlier than strictly necessary (costly, but safe). The scoring function encodes that real-world cost asymmetry directly into the metric, rather than only reporting a symmetric RMSE that would treat both error directions as equally bad.

`np.expm1(x)` computes `exp(x) - 1` with better numerical precision than `np.exp(x) - 1` for small `x` (avoids catastrophic cancellation when `x` is near zero) — a small but correct numerical-stability choice.

```python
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
        print(f"  RMSE       : {results['rmse']:.4f}" + (f"  (target <= {target_rmse})" if target_rmse else ""))
        print(f"  NASA Score : {results['nasa_score']:.2f}" + (f"  (target <= {target_nasa})" if target_nasa else ""))
        print(f"{'='*45}\n")
```

`@torch.no_grad()` disables autograd's gradient tracking for the entire `evaluate` method (a decorator form of the `with torch.no_grad():` context manager) — evaluation never needs gradients, so this both saves memory and speeds up the forward passes. `model.eval()` switches off dropout (and any BatchNorm running-stats updates, though there is none here) so evaluation is fully deterministic. The method is used identically for validation-during-training (`Trainer._train_epoch`'s sibling call) and for final test-set evaluation — same code path, so validation and test numbers are directly comparable. `print_report` is a simple formatted console summary, optionally annotated with the configured target thresholds from `config.yaml`'s `evaluation:` section.

---

## 11. Uncertainty Quantification — `src/uncertainty.py`

### 11.1 MC Dropout — the theory

MC (Monte Carlo) Dropout, from Gal & Ghahramani's 2016 paper *"Dropout as a Bayesian Approximation,"* is a lightweight technique to get calibrated predictive uncertainty from a neural network **without changing its training procedure or architecture** — it just requires dropout layers to already exist (which this model has, for regularization). The theoretical result: repeatedly running a *trained* dropout network in inference mode, but with dropout still **active** (i.e. randomly zeroing units on every forward pass), and treating the resulting distribution of outputs as approximate samples from the network's Bayesian posterior predictive distribution. The sample mean approximates the point estimate; the sample standard deviation approximates the model's epistemic uncertainty.

This project applies MC Dropout only at the FC head (see §8.4's `enable_mc_dropout`), a deliberate simplification versus full-network MC Dropout, trading some theoretical purity for training stability (recurrent dropout noise would otherwise corrupt the LSTM's sequential state).

```python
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
```

Runs `n_samples=50` (config-driven, `mc_dropout_samples`) forward passes of the *same* input `X` through the model with FC-head dropout active, stacks them into a `[50, B]` array, and returns the per-example mean and standard deviation across those 50 samples. `torch.no_grad()` is used since none of this needs gradients — it's pure inference.

```python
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
```

Assumes the MC Dropout sample distribution is approximately Gaussian and constructs a standard `mean ± z·std` interval, with `z=1.96` corresponding to a 95% confidence interval under the normal approximation (the classic 1.96 from the standard normal's 97.5th percentile). The lower bound is clipped at 0 since RUL can never be negative — a physically-motivated sanity clamp on top of the raw Gaussian math.

```python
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
        "cycles": cycles, "rul_mean": means, "rul_std": stds,
        "ci_lower": lower, "ci_upper": upper, "rul_true": rul_true,
    }
```

This is the function that powers the dashboard's "RUL Prediction" tab. For a *single* engine's full recorded history, it reconstructs — cycle by cycle — what the model *would have* predicted at each point in time, as if that cycle were the "current" moment: for each `end` from 1 to `n`, it takes all data up to that cycle, left-pads if shorter than `window_size`, otherwise takes the trailing `window_size` window, and runs full MC Dropout inference (`n_mc_samples` forward passes) on that single window. This is computationally expensive (`O(n)` separate windowed forward passes, each itself `n_mc_samples` forward passes) but gives a full RUL trajectory curve with uncertainty at every point, not just the final cycle — which is exactly what makes the dashboard's line-plus-confidence-band chart possible.

---

## 12. The Streamlit Dashboard — `app/`

### 12.1 Caching helpers — `app/utils.py`

```python
@st.cache_resource
def load_model(checkpoint_path: str, config: dict, n_features: int) -> LSTMAttentionModel:
    model = LSTMAttentionModel(n_features=n_features, **config["model"])
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
```

`@st.cache_resource` is Streamlit's decorator for caching **non-serializable, stateful objects** (models, DB connections, etc.) — the object is built once per unique set of arguments and then reused across reruns/sessions rather than rebuilt on every widget interaction (Streamlit reruns the entire script top-to-bottom on every UI interaction, so without caching, the model would be reloaded from disk on every slider drag). `weights_only=True` in `torch.load` is a security-conscious flag (available in modern PyTorch) that restricts unpickling to plain tensors only, rejecting arbitrary pickled Python objects — important since `torch.load` on an untrusted checkpoint file can otherwise execute arbitrary code via pickle.

```python
@st.cache_data
def load_test_df(subset: str, processed_dir: str) -> pd.DataFrame:
    path = os.path.join(processed_dir, f"{subset}_test.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_feature_cols(subset: str, processed_dir: str) -> list[str]:
    path = os.path.join(processed_dir, f"{subset}_features.json")
    with open(path) as f:
        return json.load(f)


def get_engine_ids(df: pd.DataFrame) -> list[int]:
    return sorted(df["unit_id"].unique().tolist())
```

`@st.cache_data` is the counterpart for **serializable, immutable data** (DataFrames, lists, dicts, arrays) — Streamlit hashes the function's arguments to decide whether to reuse a cached return value or recompute. Both loaders are cheap disk reads, but caching still avoids repeated disk I/O + deserialization on every rerun.

```python
@st.cache_data(show_spinner=False)
def compute_rul_curve(
    _model_key: str,  # cache key (checkpoint path + subset)
    unit_id: int,
    subset: str,
    processed_dir: str,
    window_size: int,
    n_mc_samples: int,
    _model_ref,  # not hashed — passed by reference via leading underscore
) -> dict:
    """
    Compute RUL curve for a single engine unit (cached per unit_id).
    The leading underscore on _model_ref tells Streamlit not to hash it.
    """
    df = load_test_df(subset, processed_dir)
    feature_cols = load_feature_cols(subset, processed_dir)
    engine_df = df[df["unit_id"] == unit_id].reset_index(drop=True)
    device = torch.device("cpu")
    return predict_rul_curve(
        _model_ref, engine_df, feature_cols, window_size, n_mc_samples, device
    )
```

This is a nice, somewhat subtle Streamlit-specific pattern worth understanding: **any parameter whose name starts with an underscore is excluded from Streamlit's cache-key hashing.** `st.cache_data` needs to hash all its arguments to know whether a cached result is reusable — but an `nn.Module` (`_model_ref`) isn't reliably or cheaply hashable, and isn't meant to be treated as "data" at all. So the function takes a separate, actually-hashable `_model_key: str` (just a string combining checkpoint path + subset) to serve as the effective cache key stand-in for "which model," while the real model object `_model_ref` rides along unhashed, purely to be used inside the function body. This lets the (expensive, `O(n)` MC-Dropout) `predict_rul_curve` computation be cached per `(unit_id, subset, ..., _model_key)` combination, so switching between already-viewed engines in the sidebar is instant, while switching to a genuinely new engine (or reloading a different model checkpoint) properly triggers recomputation.

```python
def get_attention_weights(
    model: LSTMAttentionModel,
    engine_df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int,
) -> np.ndarray:
    """
    Run a single deterministic forward pass on the last window of an engine
    and return attention weights [num_heads, seq_len, seq_len].
    """
    data = engine_df[feature_cols].values.astype(np.float32)
    n = len(data)
    if n >= window_size:
        seq = data[-window_size:]
    else:
        pad = np.zeros((window_size - n, data.shape[1]), dtype=np.float32)
        seq = np.vstack([pad, data])
    X = torch.from_numpy(seq).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        _, attn_weights = model.forward_with_attention(X)
    return attn_weights.squeeze(0).cpu().numpy()  # [num_heads, seq_len, seq_len]
```

Unlike the RUL curve, attention weights only need **one** deterministic forward pass (`model.eval()`, no MC Dropout — attention weights aren't being treated as uncertain quantities here, just inspected as-is) on the engine's most recent `window_size` cycles, using the model's `forward_with_attention` method (§8.4) to retrieve the cached per-head weights alongside the (unused, discarded via `_`) prediction.

### 12.2 Dashboard layout — `app/streamlit_app.py`

```python
st.set_page_config(page_title="Engine Health Monitor", page_icon="🔧", layout="wide")

@st.cache_data
def load_config() -> dict:
    config_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)

config = load_config()

# ── Sidebar ───────────────────────────────────────────────────────────────
st.sidebar.title("Engine Health Monitor")
subset = st.sidebar.selectbox("Dataset Subset", ["FD001", "FD002", "FD003", "FD004"], index=0)

processed_dir = config["dataset"]["processed_dir"]
checkpoint_dir = config["training"]["checkpoint_dir"]
ckpt_path = os.path.join(checkpoint_dir, f"best_{subset}.pt")

ckpt_exists = os.path.exists(ckpt_path)
data_exists = os.path.exists(os.path.join(processed_dir, f"{subset}_test.pkl"))

if not data_exists:
    st.warning(f"No processed data found for **{subset}**. Run `python train.py --subset FD001` first.")
    st.stop()
if not ckpt_exists:
    st.warning(f"No trained checkpoint found for **{subset}**...")
    st.stop()

feature_cols = load_feature_cols(subset, processed_dir)
model = load_model(ckpt_path, config, n_features=len(feature_cols))
test_df = load_test_df(subset, processed_dir)
engine_ids = get_engine_ids(test_df)

unit_id = st.sidebar.selectbox("Engine Unit", engine_ids, index=0)
show_ci = st.sidebar.checkbox("Show Confidence Intervals", value=True)
n_mc_samples = st.sidebar.slider("MC Dropout Samples", min_value=20, max_value=100, value=50, step=10)
window_size = config["dataset"]["window_size"]
```

`sys.path.insert(0, ...)` at the top of the file (not shown here, see §12.3 note) makes the project's `src`/`app` packages importable regardless of the working directory `streamlit run` was launched from. The sidebar lets the user pick: which of the 4 CMAPSS subsets to look at (each has its own preprocessed data + trained checkpoint — completely independent models), which specific test engine unit, whether to show confidence bands, and how many MC Dropout samples to use (trading off speed vs. smoother uncertainty estimates). `st.stop()` is Streamlit's clean early-exit — it halts script execution at that point (rather than continuing and hitting an error trying to load a nonexistent file) while still rendering whatever was drawn above the `st.stop()` call (the warning message).

**Tab 1 — RUL Prediction:**

```python
with tab1:
    with st.spinner("Computing RUL curve..."):
        curve = compute_rul_curve(
            _model_key=f"{ckpt_path}_{subset}", unit_id=unit_id, subset=subset,
            processed_dir=processed_dir, window_size=window_size,
            n_mc_samples=n_mc_samples, _model_ref=model,
        )

    fig = render_rul_chart(
        cycles=curve["cycles"], rul_mean=curve["rul_mean"], rul_std=curve["rul_std"],
        rul_true=curve["rul_true"], show_ci=show_ci,
    )
    st.pyplot(fig)
    plt.close(fig)

    last_mean = curve["rul_mean"][-1]
    last_std = curve["rul_std"][-1]
    last_true = curve["rul_true"][-1] if curve["rul_true"] is not None else None
    lower_95 = max(last_mean - 1.96 * last_std, 0)
    upper_95 = last_mean + 1.96 * last_std

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Predicted RUL", f"{last_mean:.1f} cycles")
    col2.metric("Uncertainty (σ)", f"±{last_std:.1f}")
    col3.metric("95% CI", f"[{lower_95:.0f}, {upper_95:.0f}]")
    if last_true is not None:
        error = last_mean - last_true
        col4.metric("True RUL", f"{last_true:.0f}", delta=f"{error:+.1f} (error)")
```

Computes the full MC-Dropout RUL curve for the selected engine (via the cached helper from §12.1), plots it with `render_rul_chart` (§12.4), then surfaces a 4-column KPI row summarizing the *final* cycle's prediction: point estimate, uncertainty (σ), 95% CI, and (if ground truth is available in this test split) the true RUL with a signed error delta. `plt.close(fig)` after `st.pyplot(fig)` is important hygiene — Matplotlib figures aren't automatically garbage-collected, and without explicitly closing them, repeated dashboard reruns would leak memory over a long session.

**Tab 2 — Attention Heatmap:**

```python
with tab2:
    engine_df = test_df[test_df["unit_id"] == unit_id].reset_index(drop=True)
    with st.spinner("Computing attention weights..."):
        attn_weights = get_attention_weights(model, engine_df, feature_cols, window_size)

    num_heads = attn_weights.shape[0]
    head_options = ["Average (all heads)"] + [f"Head {i}" for i in range(num_heads)]
    selected_head = st.selectbox("Attention Head", head_options, index=0)
    head_idx = None if selected_head == "Average (all heads)" else int(selected_head.split()[-1])

    fig = render_attention_heatmap(
        attn_weights=attn_weights, head_idx=head_idx,
        title_suffix=f" | Engine {unit_id} (last {window_size} cycles)",
    )
    st.pyplot(fig)
    plt.close(fig)
```

Lets the user pick a specific attention head (or the cross-head average) to visualize as a heatmap — directly exposing the `[num_heads, seq_len, seq_len]` tensor computed in §8.3/§8.4.

**Tab 3 — Sensor Dashboard:**

```python
with tab3:
    engine_df = test_df[test_df["unit_id"] == unit_id].reset_index(drop=True)
    cycles = engine_df["cycle"].values
    sensors_to_plot = st.multiselect("Select Sensors", feature_cols, default=feature_cols[:4])

    if not sensors_to_plot:
        st.info("Select at least one sensor above.")
    else:
        n_plots = len(sensors_to_plot)
        cols_per_row = 2
        rows = (n_plots + cols_per_row - 1) // cols_per_row
        fig, axes = plt.subplots(rows, cols_per_row, figsize=(12, 3 * rows))
        axes = np.array(axes).flatten()
        for i, sensor in enumerate(sensors_to_plot):
            ax = axes[i]
            ax.plot(cycles, engine_df[sensor].values, color="#2ca02c", linewidth=1.5)
            ax.set_title(f"Sensor {sensor}", fontsize=10)
            ax.grid(True, alpha=0.3)
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        fig.suptitle(f"Sensor Readings — Engine {unit_id} [{subset}]", fontsize=12)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
```

A simple dynamic subplot grid: user picks any subset of the (post-EWMA, post-normalization) feature columns via a multiselect, and the code computes a `rows × 2` grid (`(n_plots + cols_per_row - 1) // cols_per_row` is the standard "ceiling division" idiom for computing how many rows are needed to fit `n_plots` items at `cols_per_row` per row) and plots each selected sensor's time series. Unused trailing axes (when `n_plots` is odd, leaving one empty cell) are hidden via `.set_visible(False)` rather than left as blank/confusing empty subplots.

### 12.3 Chart components — `app/components/`

`rul_chart.py`:

```python
def render_rul_chart(
    cycles: np.ndarray, rul_mean: np.ndarray, rul_std: np.ndarray,
    rul_true: np.ndarray | None = None, show_ci: bool = True,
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
        ax.plot(cycles, rul_true, color="#d62728", linewidth=1.5, linestyle="--", label="True RUL")

    ax.set_xlabel("Engine Cycle", fontsize=11)
    ax.set_ylabel("RUL (cycles)", fontsize=11)
    ax.set_title("Remaining Useful Life Prediction", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig
```

Draws both a 68% band (`±1σ`, the standard-normal one-sigma interval) and a 95% band (`±1.96σ`) as nested, differently-opaque `fill_between` regions — a common visualization convention for showing two confidence levels at once without cluttering the chart with more than two bands. The true RUL (when available, i.e. on the labeled test split used in this dashboard) is overlaid as a dashed red line for direct visual comparison against the blue predicted-mean curve and its uncertainty bands.

`attention_heatmap.py`:

```python
def render_attention_heatmap(
    attn_weights: np.ndarray,  # [num_heads, seq_len, seq_len]
    head_idx: int | None = None,  # None = average over all heads
    title_suffix: str = "",
) -> plt.Figure:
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
        weights, ax=ax, cmap="Blues", vmin=0.0,
        xticklabels=tick_labels, yticklabels=tick_labels,
        cbar_kws={"label": "Attention weight"},
    )
    ax.set_xlabel("Key timestep (attended to)", fontsize=10)
    ax.set_ylabel("Query timestep", fontsize=10)
    ax.set_title(f"Self-Attention — {head_label}{title_suffix}", fontsize=12)
    fig.tight_layout()
    return fig
```

Uses `seaborn.heatmap` to render the `[seq_len, seq_len]` attention matrix (either a specific head, or averaged across all heads via `.mean(axis=0)`). The `tick_step` logic thins out the axis tick labels to roughly 10 visible labels regardless of `seq_len` (30 here), avoiding an unreadably dense axis — every `tick_step`-th index gets a numeric label, the rest get empty strings. Rows are query timesteps, columns are key timesteps, matching the standard way to read a self-attention matrix: row `i` shows "when the model is looking *from* timestep i, how much weight does it place on each other timestep j."

---

## 13. End-to-End Data Flow (Walking Through One Engine)

To tie everything together, here's the full journey of a single engine's data from raw file to dashboard pixel:

1. **Raw load** (`preprocess.load_raw`): `train_FD001.txt` → DataFrame with columns `unit_id, cycle, op1-3, s1-s21`.
2. **RUL target** (`add_rul_target`): each row gets `rul = min(max_cycle - cycle, 125)`.
3. **Feature selection** (`select_monotonic_features`): Spearman correlation across the whole training set picks the 14 sensors most predictive of `rul`; constant sensors score `NaN → 0` and are dropped.
4. **EWMA smoothing** (`apply_ewma`): each engine's selected sensor columns are recursively smoothed with `alpha=0.1`, grouped per `unit_id` so smoothing never crosses engine boundaries.
5. **Normalization** (`fit_zscore`/`apply_zscore` or `fit_kmeans_zscore`/K-means path): FD001/FD003 get a single global z-score; FD002/FD004 get K-means-clustered (k=6), per-regime z-scores, plus `op1-3` appended as 3 extra globally-normalized features (14 → 17).
6. **Train/val split** (`split_train_val`): whole engines (not rows) are randomly assigned to validation (20%) to prevent temporal leakage.
7. **Serialization**: three DataFrames (`train/val/test`) pickled; `feature_cols` and `norm_stats` written as JSON.
8. **Windowing** (`CMAPSSDataset`): train/val get every overlapping 30-cycle window (stride 1); test gets exactly one terminal 30-cycle window (left-padded if the engine has fewer than 30 recorded cycles).
9. **Batching** (`make_dataloaders`): `DataLoader`s batch windows into `[256, 30, F]` tensors, shuffled for train, fixed order for val/test.
10. **Forward pass** (`LSTMAttentionModel.forward`): `[B, 30, F]` → stacked LSTM → self-attention (4 heads) → global average pool → FC head → `[B, 1]` scalar RUL, plus cached per-head attention weights.
11. **Loss & optimization** (`Trainer._train_epoch`): MSE loss, Adam step (clipped to grad-norm 1.0), cosine-annealed LR.
12. **Validation & checkpointing** (`Trainer.train` + `Evaluator.evaluate`): every epoch, validation RMSE/NASA score are computed; the model's `state_dict` is saved to `best_{subset}.pt` whenever validation RMSE improves; training stops after 30 stagnant epochs.
13. **Test evaluation** (`train.py`'s final block): the *best* checkpoint (not necessarily the last epoch's weights) is reloaded and scored once on the held-out test set, reporting RMSE and NASA score against the `config.yaml` targets.
14. **Dashboard inference** (`app/utils.py` + `src/uncertainty.py`): for a chosen engine, `predict_rul_curve` reconstructs cycle-by-cycle predictions using `mc_dropout_predict` (50 stochastic FC-head-only forward passes per cycle) → mean/std → Gaussian 95%/68% CIs, rendered via Matplotlib/Seaborn in the Streamlit UI, alongside a one-shot deterministic forward pass exposing attention weights for the heatmap tab.

---

## 14. Key Design Choices, Recap

| Choice | Why |
|---|---|
| **Piecewise-linear RUL target (plateau at 125)** | Sensors in healthy operation carry no degradation signal; capping prevents the model from being forced to regress arbitrary large numbers with no informative input. |
| **Spearman (not Pearson) correlation for feature selection** | Captures monotonic-but-nonlinear sensor/RUL relationships; naturally zeroes out constant (NaN-correlation) sensors. |
| **EWMA smoothing, grouped per engine** | Suppresses sensor noise while preserving the degradation trend; grouping prevents smoothing across engine boundaries. |
| **K-means per-regime normalization for FD002/FD004** | A single global z-score would conflate regime-induced sensor variance with actual degradation signal; per-cluster normalization isolates the two. |
| **Train/val split by engine unit, not row** | Overlapping sliding windows from the same engine are highly correlated; a row-level split would leak near-duplicates across the split and inflate validation scores. |
| **LSTM + Self-Attention (not LSTM alone)** | Attention lets any timestep directly relate to any other, mitigating the information dilution of pure sequential recurrence over 30 steps. |
| **`average_attn_weights=False`** | Preserves per-head attention weights for dashboard visualization, at the cost of a slightly larger returned tensor. |
| **MC Dropout only at the FC head, not in the LSTM** | Full-network MC Dropout would inject noise into recurrent hidden states, corrupting sequence modeling; head-only dropout gives clean stochastic samples of the final scalar. |
| **NASA asymmetric scoring metric** | Encodes real maintenance economics — a missed failure (late prediction) is far costlier than an early, over-cautious one. |
| **Cosine annealing LR schedule** | Smooth, gradually-flattening decay tends to help convergence more than fixed step decays for this model size/depth. |
| **Gradient clipping (max_norm=1.0)** | Standard safeguard against exploding gradients in recurrent backprop-through-time. |
| **Config-driven design (`config.yaml`)** | Every hyperparameter lives in one file; every module accepts `config: dict` rather than hardcoding values, making experiments reproducible and diffable. |

---

## 15. Known Limitations (from README)

- **FD002/FD004 RMSE (~27–28)** is well above published state-of-the-art (~15–17) for this architecture class. The main cause: test engines in these subsets provide only 30 terminal cycles in a 6-regime environment, so the model must infer absolute health state from a short window with no earlier trajectory context. Larger models (256 hidden units, 3–4 LSTM layers) trained for 500+ epochs typically close this gap.
- Model checkpoints (`models/checkpoints/*.pt`) are excluded from git (`.gitignore`) — they must be regenerated by re-running `train.py` for each subset; they are not portable via version control as-is.
