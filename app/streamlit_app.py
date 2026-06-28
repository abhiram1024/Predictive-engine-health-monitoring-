"""
Predictive Engine Health Monitoring Dashboard.

Launch:
    streamlit run app/streamlit_app.py

Tabs:
    1. RUL Prediction  — mean RUL curve + 95% CI confidence bands
    2. Attention Heatmap — per-head self-attention weights for the last window
    3. Sensor Dashboard — smoothed sensor readings with degradation markers
"""

from __future__ import annotations

import os
import sys

# Allow imports from project root when running as `streamlit run app/streamlit_app.py`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from app.components.attention_heatmap import render_attention_heatmap
from app.components.rul_chart import render_rul_chart
from app.utils import (
    compute_rul_curve,
    get_attention_weights,
    get_engine_ids,
    load_feature_cols,
    load_model,
    load_test_df,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Engine Health Monitor",
    page_icon="🔧",
    layout="wide",
)


# ── Load global config ────────────────────────────────────────────────────────
@st.cache_data
def load_config() -> dict:
    config_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


config = load_config()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("Engine Health Monitor")
st.sidebar.markdown("---")

subset = st.sidebar.selectbox(
    "Dataset Subset",
    ["FD001", "FD002", "FD003", "FD004"],
    index=0,
)

processed_dir = config["dataset"]["processed_dir"]
checkpoint_dir = config["training"]["checkpoint_dir"]
ckpt_path = os.path.join(checkpoint_dir, f"best_{subset}.pt")

# Check whether a trained checkpoint exists for this subset
ckpt_exists = os.path.exists(ckpt_path)
data_exists = os.path.exists(os.path.join(processed_dir, f"{subset}_test.pkl"))

if not data_exists:
    st.warning(
        f"No processed data found for **{subset}**. "
        "Run `python train.py --subset FD001` first to preprocess and train."
    )
    st.stop()

if not ckpt_exists:
    st.warning(
        f"No trained checkpoint found for **{subset}** at `{ckpt_path}`. "
        "Run training first."
    )
    st.stop()

# Load feature cols first (determines n_features, which varies by subset)
feature_cols = load_feature_cols(subset, processed_dir)
model = load_model(ckpt_path, config, n_features=len(feature_cols))
test_df = load_test_df(subset, processed_dir)
engine_ids = get_engine_ids(test_df)

unit_id = st.sidebar.selectbox("Engine Unit", engine_ids, index=0)
show_ci = st.sidebar.checkbox("Show Confidence Intervals", value=True)
n_mc_samples = st.sidebar.slider("MC Dropout Samples", min_value=20, max_value=100, value=50, step=10)
window_size = config["dataset"]["window_size"]

st.sidebar.markdown("---")
st.sidebar.caption(f"Window size: {window_size} cycles | Features: {len(feature_cols)}")

# ── Main area ────────────────────────────────────────────────────────────────
st.title("Predictive Engine Health Monitoring")
st.caption(f"Subset: **{subset}** | Engine unit: **{unit_id}** | Model: LSTM + Multi-Head Attention")

tab1, tab2, tab3 = st.tabs(["RUL Prediction", "Attention Heatmap", "Sensor Dashboard"])

# ── Tab 1: RUL Prediction ────────────────────────────────────────────────────
with tab1:
    with st.spinner("Computing RUL curve..."):
        curve = compute_rul_curve(
            _model_key=f"{ckpt_path}_{subset}",
            unit_id=unit_id,
            subset=subset,
            processed_dir=processed_dir,
            window_size=window_size,
            n_mc_samples=n_mc_samples,
            _model_ref=model,
        )

    fig = render_rul_chart(
        cycles=curve["cycles"],
        rul_mean=curve["rul_mean"],
        rul_std=curve["rul_std"],
        rul_true=curve["rul_true"],
        show_ci=show_ci,
    )
    st.pyplot(fig)
    plt.close(fig)

    # Summary metrics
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

# ── Tab 2: Attention Heatmap ─────────────────────────────────────────────────
with tab2:
    engine_df = test_df[test_df["unit_id"] == unit_id].reset_index(drop=True)

    with st.spinner("Computing attention weights..."):
        attn_weights = get_attention_weights(model, engine_df, feature_cols, window_size)

    num_heads = attn_weights.shape[0]
    head_options = ["Average (all heads)"] + [f"Head {i}" for i in range(num_heads)]
    selected_head = st.selectbox("Attention Head", head_options, index=0)
    head_idx = None if selected_head == "Average (all heads)" else int(selected_head.split()[-1])

    fig = render_attention_heatmap(
        attn_weights=attn_weights,
        head_idx=head_idx,
        title_suffix=f" | Engine {unit_id} (last {window_size} cycles)",
    )
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Heatmap shows which timesteps (key axis) each query timestep attends to. "
        "Strong attention mass near the diagonal indicates local focus; "
        "off-diagonal mass indicates long-range temporal dependencies."
    )

# ── Tab 3: Sensor Dashboard ──────────────────────────────────────────────────
with tab3:
    engine_df = test_df[test_df["unit_id"] == unit_id].reset_index(drop=True)
    cycles = engine_df["cycle"].values

    sensors_to_plot = st.multiselect(
        "Select Sensors",
        feature_cols,
        default=feature_cols[:4],
    )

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
            ax.set_xlabel("Cycle", fontsize=8)
            ax.set_ylabel("Normalised value", fontsize=8)
            ax.grid(True, alpha=0.3)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle(f"Sensor Readings — Engine {unit_id} [{subset}]", fontsize=12)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "Sensor values shown post-EWMA smoothing and z-score normalisation. "
        "Upward or downward trends late in the cycle indicate active degradation."
    )
