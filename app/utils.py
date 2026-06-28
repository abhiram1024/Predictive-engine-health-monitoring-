"""
Streamlit caching helpers for model loading, data loading, and per-engine prediction.
"""

from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.models.lstm_attention import LSTMAttentionModel
from src.uncertainty import mc_dropout_predict, confidence_interval, predict_rul_curve


@st.cache_resource
def load_model(checkpoint_path: str, config: dict, n_features: int) -> LSTMAttentionModel:
    model = LSTMAttentionModel(n_features=n_features, **config["model"])
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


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
