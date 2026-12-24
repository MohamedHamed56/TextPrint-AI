"""
Comprehensive Model Comparison & Research Analysis for TextPrint AI (Member 4).

Evaluates both trained models (Feedforward NN and Sequence LSTM) on the identical
held-out Test split (`dataset/splits/test.parquet`) and conducts empirical studies on:
1. Overall & Per-Class Performance (Accuracy, Precision, Recall, Macro/Weighted F1, Speed)
2. Overfitting / Underfitting & Generalization Gap Analysis
3. Intra-Lab (Sibling Model) vs Cross-Lab Confusion Analysis
4. Class Imbalance Impact (Training Support vs Test F1)
5. Unseen-Prompt Generalization & Controlled Prompt-Leakage Experiment
6. Effect of Passage Text Length on NN and LSTM Accuracy
7. Controlled Surface-Edit / Perturbation Robustness Experiment
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.evaluation.metrics_utils import (
    compute_classification_metrics,
    get_top_confused_pairs,
    save_json,
)
from src.models.lstm_model import predict_lstm_single_or_batch
from src.models.nn_model import predict_nn_single_or_batch
from src.preprocessing.text_cleaner import CLASS_NAMES, MODEL_TO_LAB

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"
NN_MODEL_DIR = PROJECT_ROOT / "models" / "nn"
LSTM_MODEL_DIR = PROJECT_ROOT / "models" / "lstm"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

RANDOM_SEED = 42

# Controlled synonym/transition replacements for the surface-edit perturbation experiment
_SYNONYM_SWAPS = {
    r"\bhowever\b": "nevertheless",
    r"\bmoreover\b": "furthermore",
    r"\btherefore\b": "consequently",
    r"\badditionally\b": "also",
    r"\bcrucial\b": "important",
    r"\bsignificant\b": "notable",
    r"\bdemonstrates\b": "shows",
    r"\butilize\b": "use",
    r"\beneath\b": "under",
    r"\bamidst\b": "among",
    r"\bwhilst\b": "while",
    r"\bremarkable\b": "striking",
}


def apply_light_surface_edits(text: str, rng: np.random.Generator) -> str:
    """
    Simulate light post-editing of AI text:
    1. Replace em-dashes / en-dashes with standard commas or hyphens.
    2. Swap common transitional / stylistic marker words with synonyms.
    """
    edited = text.replace("—", ", ").replace("–", "-")
    for pattern, repl in _SYNONYM_SWAPS.items():
        edited = re.sub(pattern, repl, edited, flags=re.IGNORECASE)
    return edited


def apply_moderate_word_drop_and_edits(text: str, rng: np.random.Generator, drop_prob: float = 0.12) -> str:
    """
    Simulate heavier editing: apply surface punctuation/synonym edits AND randomly drop
    ~12% of non-essential tokens to disrupt local n-grams and word rhythms.
    """
    edited = apply_light_surface_edits(text, rng)
    words = edited.split()
    if len(words) <= 12:
        return edited
    kept = [w for w in words if rng.random() > drop_prob]
    return " ".join(kept) if len(kept) >= 8 else edited


def run_prompt_leakage_experiment(subset_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Controlled experiment comparing Naive Random Split (allowing the same prompt in Train & Test)
    vs Prompt-Grouped Split (strictly disjoint prompts) on the verified prompt-annotated passages.
    Uses an identical fast TF-IDF + LogisticRegression probe so only the split regime varies.
    """
    prompt_df = subset_df[subset_df["has_prompt_id"]].reset_index(drop=True)
    y = prompt_df["label_id"].to_numpy(dtype=np.int32)
    groups = prompt_df["split_group"].to_numpy()

    # Regime A: Prompt-Grouped 5-fold split (take fold 0 as 20% test)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    grp_train_idx, grp_test_idx = next(sgkf.split(prompt_df, y, groups))

    # Regime B: Naive Stratified Random 5-fold split (same train/test sizes, prompts shared)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rnd_train_idx, rnd_test_idx = next(skf.split(prompt_df, y))

    shared_prompts_random = len(
        set(groups[rnd_train_idx]) & set(groups[rnd_test_idx])
    )
    shared_prompts_grouped = len(
        set(groups[grp_train_idx]) & set(groups[grp_test_idx])
    )

    results = {}
    for regime_name, tr_idx, te_idx, overlap in [
        ("Prompt-Grouped Split (Zero Overlap)", grp_train_idx, grp_test_idx, shared_prompts_grouped),
        ("Naive Random Split (Prompt Overlap)", rnd_train_idx, rnd_test_idx, shared_prompts_random),
    ]:
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
        X_tr = vec.fit_transform(prompt_df.iloc[tr_idx]["text_nn"])
        X_te = vec.transform(prompt_df.iloc[te_idx]["text_nn"])
        clf = LogisticRegression(max_iter=400, C=2.0)
        clf.fit(X_tr, y[tr_idx])
        preds = clf.predict(X_te)
        results[regime_name] = {
            "train_rows": int(len(tr_idx)),
            "test_rows": int(len(te_idx)),
            "shared_prompts_between_train_test": int(overlap),
            "test_accuracy": round(float(accuracy_score(y[te_idx], preds)), 4),
            "test_macro_f1": round(float(f1_score(y[te_idx], preds, average="macro")), 4),
        }
    return results


def compute_intra_vs_cross_lab_errors(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Quantify how many classification errors stay within the same AI lab vs cross labs."""
    true_labs = np.array([MODEL_TO_LAB[CLASS_NAMES[i]] for i in y_true])
    pred_labs = np.array([MODEL_TO_LAB[CLASS_NAMES[i]] for i in y_pred])

    errors_mask = y_true != y_pred
    total_errors = int(errors_mask.sum())
    intra_lab_errors = int((errors_mask & (true_labs == pred_labs)).sum())
    cross_lab_errors = total_errors - intra_lab_errors
    lab_level_accuracy = float((true_labs == pred_labs).mean())

    return {
        "lab_level_accuracy": round(lab_level_accuracy, 4),
        "total_model_errors": total_errors,
        "intra_lab_sibling_errors": intra_lab_errors,
        "intra_lab_error_share_pct": round(intra_lab_errors / max(total_errors, 1) * 100.0, 2),
        "cross_lab_errors": cross_lab_errors,
        "cross_lab_error_share_pct": round(cross_lab_errors / max(total_errors, 1) * 100.0, 2),
    }


def run_full_comparison_and_research() -> Dict[str, Any]:
    """Execute all Phase 4 comparison benchmarks, error analyses, and figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print("[Eval 1/6] Loading metrics, test predictions, and dataset splits ...")
    with open(METRICS_DIR / "nn_metrics.json", "r", encoding="utf-8") as f:
        nn_data = json.load(f)
    with open(METRICS_DIR / "lstm_metrics.json", "r", encoding="utf-8") as f:
        lstm_data = json.load(f)

    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet")
    subset_df = pd.read_parquet(PROCESSED_DIR / "cleaned_subset.parquet")

    nn_npz = np.load(METRICS_DIR / "nn_test_predictions.npz")
    lstm_npz = np.load(METRICS_DIR / "lstm_test_predictions.npz")

    y_true = test_df["label_id"].to_numpy(dtype=np.int32)
    nn_pred = nn_npz["y_pred"]
    nn_prob = nn_npz["y_prob"]
    lstm_pred = lstm_npz["y_pred"]
    lstm_prob = lstm_npz["y_prob"]

    nn_tm = nn_data["test_metrics"]
    lstm_tm = lstm_data["test_metrics"]

    # 1. Head-to-head overall metric bar chart
    print("[Eval 2/6] Plotting overall & per-class NN vs LSTM comparisons ...")
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    metric_labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]
    nn_vals = [nn_tm[k] for k in metric_keys]
    lstm_vals = [lstm_tm[k] for k in metric_keys]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(metric_keys))
    w = 0.35
    ax.bar(x - w / 2, nn_vals, width=w, label="Feedforward NN (TF-IDF)", color="#2563eb")
    ax.bar(x + w / 2, lstm_vals, width=w, label="Sequence LSTM (Embeddings)", color="#7c3aed")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="bold")
    ax.set_ylim(0, min(1.0, max(max(nn_vals), max(lstm_vals)) + 0.14))
    ax.set_ylabel("Score on Held-Out Test Split (10,863 Passages)")
    ax.set_title("TextPrint AI — Feedforward NN vs LSTM Test Performance", fontsize=13, fontweight="bold")
    ax.legend()
    for i in range(len(x)):
        ax.text(i - w / 2, nn_vals[i] + 0.01, f"{nn_vals[i]:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, lstm_vals[i] + 0.01, f"{lstm_vals[i]:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparison_overall_metrics.png", dpi=160)
    plt.close(fig)

    # Per-class F1 comparison
    nn_f1s = [nn_tm["per_class"][c]["f1_score"] for c in CLASS_NAMES]
    lstm_f1s = [lstm_tm["per_class"][c]["f1_score"] for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(14, 6.2))
    x_cls = np.arange(len(CLASS_NAMES))
    ax.bar(x_cls - 0.19, nn_f1s, width=0.38, label="Feedforward NN (TF-IDF)", color="#2563eb")
    ax.bar(x_cls + 0.19, lstm_f1s, width=0.38, label="Sequence LSTM", color="#7c3aed")
    ax.set_xticks(x_cls)
    ax.set_xticklabels(CLASS_NAMES, rotation=50, ha="right", fontsize=9)
    ax.set_ylabel("Test F1-Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("Per-Class F1-Score Across All 18 LLMs: NN vs LSTM", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparison_per_class_f1.png", dpi=160)
    plt.close(fig)

    # 2. Overfitting & Generalization Gap Analysis
    nn_hist = nn_data["history"]
    lstm_hist = lstm_data["history"]
    nn_best_ep = int(np.argmin(nn_hist["val_loss"]))
    lstm_best_ep = int(np.argmin(lstm_hist["val_loss"]))
    overfitting_analysis = {
        "nn": {
            "best_epoch": nn_best_ep + 1,
            "total_epochs_ran": len(nn_hist["loss"]),
            "train_acc_at_best_val_loss": round(float(nn_hist["accuracy"][nn_best_ep]), 4),
            "val_acc_at_best_val_loss": round(float(nn_hist["val_accuracy"][nn_best_ep]), 4),
            "acc_generalization_gap": round(
                float(nn_hist["accuracy"][nn_best_ep] - nn_hist["val_accuracy"][nn_best_ep]), 4
            ),
            "train_loss_at_best": round(float(nn_hist["loss"][nn_best_ep]), 4),
            "val_loss_at_best": round(float(nn_hist["val_loss"][nn_best_ep]), 4),
        },
        "lstm": {
            "best_epoch": lstm_best_ep + 1,
            "total_epochs_ran": len(lstm_hist["loss"]),
            "train_acc_at_best_val_loss": round(float(lstm_hist["accuracy"][lstm_best_ep]), 4),
            "val_acc_at_best_val_loss": round(float(lstm_hist["val_accuracy"][lstm_best_ep]), 4),
            "acc_generalization_gap": round(
                float(lstm_hist["accuracy"][lstm_best_ep] - lstm_hist["val_accuracy"][lstm_best_ep]), 4
            ),
            "train_loss_at_best": round(float(lstm_hist["loss"][lstm_best_ep]), 4),
            "val_loss_at_best": round(float(lstm_hist["val_loss"][lstm_best_ep]), 4),
        },
    }

    # 3. Intra-lab vs Cross-lab error breakdown & Model agreement
    print("[Eval 3/6] Analyzing sibling-model confusion and class imbalance impact ...")
    nn_lab_err = compute_intra_vs_cross_lab_errors(y_true, nn_pred)
    lstm_lab_err = compute_intra_vs_cross_lab_errors(y_true, lstm_pred)
    agreement_rate = float((nn_pred == lstm_pred).mean())
    both_correct_rate = float(((nn_pred == y_true) & (lstm_pred == y_true)).mean())
    either_correct_rate = float(((nn_pred == y_true) | (lstm_pred == y_true)).mean())

    # Class imbalance scatter: Training Support vs Test F1
    train_counts = train_df["model"].value_counts().reindex(CLASS_NAMES).to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.scatter(train_counts, nn_f1s, color="#2563eb", s=65, label="Feedforward NN", alpha=0.85)
    ax.scatter(train_counts, lstm_f1s, color="#7c3aed", s=65, marker="s", label="Sequence LSTM", alpha=0.85)
    for idx, cname in enumerate(["qwen3.8-max", "gemini-3.7-flash", "claude-opus-5", "gpt-5.6-luna"]):
        c_i = CLASS_NAMES.index(cname)
        ax.annotate(cname, (train_counts[c_i], nn_f1s[c_i] + 0.015), fontsize=8.5, ha="center")
    ax.set_xlabel("Training Passages per Class")
    ax.set_ylabel("Test F1-Score")
    ax.set_title("Effect of Class Imbalance: Training Support vs Test F1-Score", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparison_imbalance_vs_f1.png", dpi=160)
    plt.close(fig)

    # 4. Text Length Effect Analysis
    print("[Eval 4/6] Evaluating performance across passage word-length buckets ...")
    bins = [0, 70, 120, 170, 1000]
    bin_labels = ["Short (15-69w)", "Medium (70-119w)", "Long (120-169w)", "Very Long (170+w)"]
    length_buckets = pd.cut(test_df["word_count"], bins=bins, labels=bin_labels, right=False)

    length_analysis = []
    for b_label in bin_labels:
        b_mask = (length_buckets == b_label).to_numpy()
        if b_mask.sum() == 0:
            continue
        length_analysis.append({
            "length_bucket": b_label,
            "num_samples": int(b_mask.sum()),
            "nn_accuracy": round(float(accuracy_score(y_true[b_mask], nn_pred[b_mask])), 4),
            "nn_macro_f1": round(float(f1_score(y_true[b_mask], nn_pred[b_mask], average="macro", zero_division=0)), 4),
            "lstm_accuracy": round(float(accuracy_score(y_true[b_mask], lstm_pred[b_mask])), 4),
            "lstm_macro_f1": round(float(f1_score(y_true[b_mask], lstm_pred[b_mask], average="macro", zero_division=0)), 4),
        })

    len_df = pd.DataFrame(length_analysis)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(len_df["length_bucket"], len_df["nn_accuracy"], "o-", linewidth=2.2, color="#2563eb", label="NN Accuracy")
    ax.plot(len_df["length_bucket"], len_df["lstm_accuracy"], "s--", linewidth=2.2, color="#7c3aed", label="LSTM Accuracy")
    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Passage Word-Count Bucket")
    ax.set_title("Effect of Passage Length on LLM Fingerprinting Accuracy", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparison_accuracy_by_length.png", dpi=160)
    plt.close(fig)

    # 5. Controlled Prompt-Leakage Experiment
    print("[Eval 5/6] Running controlled prompt-leakage vs prompt-grouped split experiment ...")
    leakage_exp = run_prompt_leakage_experiment(subset_df)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    regimes = list(leakage_exp.keys())
    reg_acc = [leakage_exp[r]["test_accuracy"] for r in regimes]
    reg_f1 = [leakage_exp[r]["test_macro_f1"] for r in regimes]
    xr = np.arange(len(regimes))
    ax.bar(xr - 0.18, reg_acc, width=0.35, label="Test Accuracy", color="#0284c7")
    ax.bar(xr + 0.18, reg_f1, width=0.35, label="Test Macro F1", color="#14b8a6")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontweight="bold")
    ax.set_ylim(0, min(1.0, max(reg_acc) + 0.15))
    ax.set_ylabel("Score")
    ax.set_title("Controlled Prompt-Leakage Study (Identical TF-IDF Probe)", fontweight="bold")
    ax.legend()
    for i in range(len(xr)):
        ax.text(i - 0.18, reg_acc[i] + 0.01, f"{reg_acc[i]:.4f}", ha="center", fontsize=9)
        ax.text(i + 0.18, reg_f1[i] + 0.01, f"{reg_f1[i]:.4f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparison_prompt_leakage_study.png", dpi=160)
    plt.close(fig)

    # 6. Controlled Surface-Edit / Perturbation Robustness Test on 1,000 Test Passages
    print("[Eval 6/6] Running surface-edit & word-drop robustness test on 1,000 test passages ...")
    nn_model = tf.keras.models.load_model(NN_MODEL_DIR / "nn_model.keras")
    nn_vec = joblib.load(NN_MODEL_DIR / "tfidf_vectorizer.joblib")
    lstm_model = tf.keras.models.load_model(LSTM_MODEL_DIR / "lstm_model.keras")
    lstm_tok = joblib.load(LSTM_MODEL_DIR / "lstm_tokenizer.joblib")
    with open(LSTM_MODEL_DIR / "lstm_config.json", "r", encoding="utf-8") as f:
        lstm_cfg = json.load(f)

    rng = np.random.default_rng(RANDOM_SEED)
    rob_sample = test_df.sample(n=min(1000, len(test_df)), random_state=RANDOM_SEED).reset_index(drop=True)
    y_rob = rob_sample["label_id"].to_numpy(dtype=np.int32)

    orig_texts = rob_sample["text"].tolist()
    light_texts = [apply_light_surface_edits(t, rng) for t in orig_texts]
    mod_texts = [apply_moderate_word_drop_and_edits(t, rng, drop_prob=0.12) for t in orig_texts]

    robustness_results = []
    for cond_name, texts_cond in [
        ("Original Unedited Text", orig_texts),
        ("Light Edits (Dash + Synonym Swaps)", light_texts),
        ("Moderate Edits (+12% Word Drop)", mod_texts),
    ]:
        p_nn = np.argmax(predict_nn_single_or_batch(texts_cond, nn_model, nn_vec), axis=1)
        p_lstm = np.argmax(
            predict_lstm_single_or_batch(texts_cond, lstm_model, lstm_tok, max_len=lstm_cfg["max_len"]),
            axis=1,
        )
        robustness_results.append({
            "condition": cond_name,
            "num_samples": len(texts_cond),
            "nn_accuracy": round(float(accuracy_score(y_rob, p_nn)), 4),
            "nn_macro_f1": round(float(f1_score(y_rob, p_nn, average="macro", zero_division=0)), 4),
            "lstm_accuracy": round(float(accuracy_score(y_rob, p_lstm)), 4),
            "lstm_macro_f1": round(float(f1_score(y_rob, p_lstm, average="macro", zero_division=0)), 4),
        })

    rob_df = pd.DataFrame(robustness_results)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x_rob = np.arange(len(rob_df))
    ax.bar(x_rob - 0.18, rob_df["nn_accuracy"], width=0.35, label="Feedforward NN", color="#2563eb")
    ax.bar(x_rob + 0.18, rob_df["lstm_accuracy"], width=0.35, label="Sequence LSTM", color="#7c3aed")
    ax.set_xticks(x_rob)
    ax.set_xticklabels(rob_df["condition"], rotation=10, ha="right")
    ax.set_ylim(0, min(1.0, max(rob_df["nn_accuracy"].max(), rob_df["lstm_accuracy"].max()) + 0.15))
    ax.set_ylabel("Accuracy (1,000 Stratified Test Passages)")
    ax.set_title("Robustness to Controlled Surface Edits & Token Deletion", fontweight="bold")
    ax.legend()
    for i, row in rob_df.iterrows():
        ax.text(i - 0.18, row["nn_accuracy"] + 0.01, f"{row['nn_accuracy']:.3f}", ha="center", fontsize=9)
        ax.text(i + 0.18, row["lstm_accuracy"] + 0.01, f"{row['lstm_accuracy']:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparison_robustness_edits.png", dpi=160)
    plt.close(fig)

    # Sample concrete error examples for qualitative error analysis in notebook & docs
    error_indices = np.where((nn_pred != y_true) & (lstm_pred != y_true))[0][:6]
    sample_hard_errors = []
    for idx in error_indices:
        row = test_df.iloc[idx]
        sample_hard_errors.append({
            "record_id": row["record_id"],
            "true_model": row["model"],
            "true_lab": row["lab"],
            "nn_predicted": CLASS_NAMES[int(nn_pred[idx])],
            "nn_confidence": round(float(nn_prob[idx, nn_pred[idx]]), 4),
            "lstm_predicted": CLASS_NAMES[int(lstm_pred[idx])],
            "lstm_confidence": round(float(lstm_prob[idx, lstm_pred[idx]]), 4),
            "word_count": int(row["word_count"]),
            "text_snippet": str(row["text"])[:220],
        })

    comparison_summary = {
        "test_samples": int(len(y_true)),
        "nn_vs_lstm_head_to_head": {
            "Feedforward_NN": {
                "accuracy": nn_tm["accuracy"],
                "macro_precision": nn_tm["macro_precision"],
                "macro_recall": nn_tm["macro_recall"],
                "macro_f1": nn_tm["macro_f1"],
                "weighted_f1": nn_tm["weighted_f1"],
                "training_time_sec": nn_tm["training_time_sec"],
                "inference_ms_per_sample": nn_tm["inference_ms_per_sample"],
                "verified_unseen_prompt_accuracy": nn_data["verified_unseen_prompt_test_summary"]["accuracy"],
                "verified_unseen_prompt_macro_f1": nn_data["verified_unseen_prompt_test_summary"]["macro_f1"],
                **nn_lab_err,
            },
            "Sequence_LSTM": {
                "accuracy": lstm_tm["accuracy"],
                "macro_precision": lstm_tm["macro_precision"],
                "macro_recall": lstm_tm["macro_recall"],
                "macro_f1": lstm_tm["macro_f1"],
                "weighted_f1": lstm_tm["weighted_f1"],
                "training_time_sec": lstm_tm["training_time_sec"],
                "inference_ms_per_sample": lstm_tm["inference_ms_per_sample"],
                "verified_unseen_prompt_accuracy": lstm_data["verified_unseen_prompt_test_summary"]["accuracy"],
                "verified_unseen_prompt_macro_f1": lstm_data["verified_unseen_prompt_test_summary"]["macro_f1"],
                **lstm_lab_err,
            },
        },
        "model_agreement": {
            "prediction_agreement_rate": round(agreement_rate, 4),
            "both_models_correct_rate": round(both_correct_rate, 4),
            "at_least_one_model_correct_rate": round(either_correct_rate, 4),
        },
        "overfitting_analysis": overfitting_analysis,
        "nn_top_confused_pairs": nn_tm["top_confused_pairs"][:10],
        "lstm_top_confused_pairs": lstm_tm["top_confused_pairs"][:10],
        "length_bucket_analysis": length_analysis,
        "prompt_leakage_experiment": leakage_exp,
        "surface_edit_robustness_experiment": robustness_results,
        "sample_hard_misclassifications": sample_hard_errors,
    }

    save_json(comparison_summary, METRICS_DIR / "comparison_metrics.json")
    print("Saved complete comparison & research findings to results/metrics/comparison_metrics.json")
    return comparison_summary


if __name__ == "__main__":
    run_full_comparison_and_research()
