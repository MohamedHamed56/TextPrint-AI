"""
Shared loading, caching, and inference helpers for the TextPrint AI Streamlit application.

Ensures:
- Exact training preprocessing (`clean_text_for_nn` and `clean_text_for_lstm`) is reused.
- Identical canonical `CLASS_NAMES` ordering (0..17) is enforced across both models.
- Missing models, metrics, or dataset files are handled gracefully without fake numbers.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.lstm_model import texts_to_padded_sequences
from src.preprocessing.text_cleaner import (
    CLASS_NAMES,
    MODEL_TO_LAB,
    clean_text_for_lstm,
    clean_text_for_nn,
)

NN_MODEL_PATH = PROJECT_ROOT / "models" / "nn" / "nn_model.keras"
NN_VEC_PATH = PROJECT_ROOT / "models" / "nn" / "tfidf_vectorizer.joblib"
LSTM_MODEL_PATH = PROJECT_ROOT / "models" / "lstm" / "lstm_model.keras"
LSTM_TOK_PATH = PROJECT_ROOT / "models" / "lstm" / "lstm_tokenizer.joblib"
LSTM_CFG_PATH = PROJECT_ROOT / "models" / "lstm" / "lstm_config.json"

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"

LAB_DISPLAY_NAMES: Dict[str, str] = {
    "openai": "OpenAI (GPT Family)",
    "anthropic": "Anthropic (Claude Family)",
    "google": "Google (Gemini Family)",
    "zai": "Z.ai (GLM Family)",
    "moonshot": "Moonshot AI (Kimi)",
    "qwen": "Alibaba Cloud (Qwen)",
}


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    """Load a JSON file safely, returning None if it has not been generated yet."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading Feedforward Neural Network & TF-IDF Vectorizer...")
def load_nn_artifacts() -> Tuple[Optional[tf.keras.Model], Any, Optional[str]]:
    """Load the saved Keras FFNN model and fitted scikit-learn TF-IDF vectorizer."""
    if not NN_MODEL_PATH.exists() or not NN_VEC_PATH.exists():
        return None, None, "Feedforward NN artifacts not found in `models/nn/`. Please run Phase 2 training first."
    try:
        model = tf.keras.models.load_model(NN_MODEL_PATH)
        vectorizer = joblib.load(NN_VEC_PATH)
        return model, vectorizer, None
    except Exception as exc:
        return None, None, f"Failed to load Feedforward NN: {exc}"


@st.cache_resource(show_spinner="Loading Sequence LSTM Model & Tokenizer...")
def load_lstm_artifacts() -> Tuple[Optional[tf.keras.Model], Any, Optional[Dict[str, Any]], Optional[str]]:
    """Load the saved Keras LSTM model, fitted Tokenizer, and sequence configuration."""
    if not LSTM_MODEL_PATH.exists() or not LSTM_TOK_PATH.exists() or not LSTM_CFG_PATH.exists():
        return None, None, None, "LSTM artifacts not found in `models/lstm/`. Please run Phase 3 training first."
    try:
        model = tf.keras.models.load_model(LSTM_MODEL_PATH)
        tokenizer = joblib.load(LSTM_TOK_PATH)
        with open(LSTM_CFG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return model, tokenizer, cfg, None
    except Exception as exc:
        return None, None, None, f"Failed to load LSTM model: {exc}"


@st.cache_data(show_spinner=False)
def load_sample_test_passages(per_class: int = 2) -> Optional[pd.DataFrame]:
    """Load a small stratified sample of real held-out test passages for interactive testing."""
    test_path = SPLITS_DIR / "test.parquet"
    if not test_path.exists():
        return None
    df = pd.read_parquet(test_path, columns=["record_id", "model", "lab", "word_count", "text"])
    sampled = (
        df.sort_values(["model", "record_id"])
        .groupby("model", as_index=False)
        .head(per_class)
        .reset_index(drop=True)
    )
    return sampled


def predict_with_nn(raw_text: str, model: tf.keras.Model, vectorizer: Any) -> Dict[str, Any]:
    """Run single-text inference through the exact NN cleaning + TF-IDF pipeline."""
    t0 = time.perf_counter()
    cleaned = clean_text_for_nn(raw_text)
    X_sparse = vectorizer.transform([cleaned])
    X_dense = X_sparse.toarray().astype(np.float32)
    probs = model.predict(X_dense, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return format_prediction_output(probs, cleaned, elapsed_ms, int(X_sparse.nnz))


def predict_with_lstm(
    raw_text: str,
    model: tf.keras.Model,
    tokenizer: Any,
    max_len: int,
) -> Dict[str, Any]:
    """Run single-text inference through the exact LSTM cleaning + tokenization + pre-padding pipeline."""
    t0 = time.perf_counter()
    cleaned = clean_text_for_lstm(raw_text)
    X_pad = texts_to_padded_sequences([cleaned], tokenizer, max_len=max_len)
    non_zero_tokens = int(np.count_nonzero(X_pad[0]))
    probs = model.predict(X_pad, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return format_prediction_output(probs, cleaned, elapsed_ms, non_zero_tokens)


def format_prediction_output(
    probs: np.ndarray,
    cleaned_text: str,
    inference_ms: float,
    active_features: int,
) -> Dict[str, Any]:
    """Package raw 18-class softmax probabilities into a structured dictionary for UI display."""
    top_idx = int(np.argmax(probs))
    pred_model = CLASS_NAMES[top_idx]
    pred_lab = MODEL_TO_LAB[pred_model]

    prob_df = pd.DataFrame({
        "LLM Class": CLASS_NAMES,
        "AI Lab": [MODEL_TO_LAB[c] for c in CLASS_NAMES],
        "Probability": probs.astype(float),
        "Confidence (%)": np.round(probs.astype(float) * 100.0, 2),
    }).sort_values("Probability", ascending=False).reset_index(drop=True)

    lab_probs = (
        prob_df.groupby("AI Lab")["Confidence (%)"]
        .sum()
        .sort_values(ascending=False)
        .round(2)
        .to_dict()
    )

    return {
        "predicted_model": pred_model,
        "predicted_lab": pred_lab,
        "predicted_lab_display": LAB_DISPLAY_NAMES.get(pred_lab, pred_lab),
        "confidence_pct": round(float(probs[top_idx]) * 100.0, 2),
        "lab_confidence_pct": round(float(lab_probs.get(pred_lab, 0.0)), 2),
        "inference_ms": round(inference_ms, 2),
        "active_features": active_features,
        "cleaned_preview": cleaned_text[:280],
        "prob_table": prob_df,
        "lab_probs": lab_probs,
    }
