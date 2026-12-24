"""
Shared evaluation metrics and visualization helpers for TextPrint AI.

Used by:
- Member 2 (Feedforward Neural Network evaluation)
- Member 3 (LSTM evaluation)
- Member 4 (Head-to-head comparison, error analysis, and generalization studies)
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.preprocessing.text_cleaner import CLASS_NAMES


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
    training_time_sec: Optional[float] = None,
    inference_time_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute all required classification metrics on identical label ordering (0..17).
    """
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    for idx, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1_score": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }

    n_samples = int(len(y_true))
    ms_per_sample = (
        round((inference_time_sec / n_samples) * 1000.0, 4)
        if (inference_time_sec is not None and n_samples > 0)
        else None
    )

    return {
        "num_samples": n_samples,
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "training_time_sec": round(float(training_time_sec), 2) if training_time_sec is not None else None,
        "inference_time_sec": round(float(inference_time_sec), 4) if inference_time_sec is not None else None,
        "inference_ms_per_sample": ms_per_sample,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }


def plot_training_history(
    history_dict: Dict[str, List[float]],
    model_title: str,
    save_path: Path,
) -> None:
    """Plot and save side-by-side Training vs Validation Accuracy and Loss curves."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Accuracy subplot
    axes[0].plot(epochs, history_dict["accuracy"], "o-", label="Train Accuracy", color="#2563eb", linewidth=2)
    axes[0].plot(epochs, history_dict["val_accuracy"], "s--", label="Val Accuracy", color="#dc2626", linewidth=2)
    axes[0].set_title(f"{model_title} — Accuracy over Epochs", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    # Loss subplot
    axes[1].plot(epochs, history_dict["loss"], "o-", label="Train Loss", color="#2563eb", linewidth=2)
    axes[1].plot(epochs, history_dict["val_loss"], "s--", label="Val Loss", color="#dc2626", linewidth=2)
    axes[1].set_title(f"{model_title} — Loss over Epochs", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: Path,
    normalize: bool = True,
) -> None:
    """Plot an 18x18 confusion matrix (row-normalized % or raw counts) and save to PNG."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white")

    cm_arr = np.array(cm, dtype=np.float64)
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        plot_data = (cm_arr / row_sums) * 100.0
        fmt = ".0f"
        cbar_label = "Row Recall (%)"
    else:
        plot_data = cm_arr
        fmt = ".0f"
        cbar_label = "Passage Count"

    fig, ax = plt.subplots(figsize=(13, 10.5))
    sns.heatmap(
        plot_data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": cbar_label},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted LLM Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True LLM Class", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=55, labelsize=8.5)
    ax.tick_params(axis="y", rotation=0, labelsize=8.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def get_top_confused_pairs(
    cm: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Return the top off-diagonal (True -> Predicted) confusion pairs ranked by count."""
    cm_arr = np.array(cm, dtype=np.int64)
    row_totals = cm_arr.sum(axis=1)
    pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm_arr[i, j] > 0:
                pairs.append({
                    "true_model": class_names[i],
                    "predicted_model": class_names[j],
                    "count": int(cm_arr[i, j]),
                    "pct_of_true_class": round(float(cm_arr[i, j] / max(row_totals[i], 1) * 100.0), 2),
                })
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]


def save_json(data: Dict[str, Any], path: Path) -> None:
    """Save a dictionary cleanly as UTF-8 formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
