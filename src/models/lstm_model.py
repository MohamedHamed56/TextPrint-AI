"""
Long Short-Term Memory (LSTM) sequence classification pipeline for TextPrint AI (Member 3).

Pipeline:
Raw Text -> clean_text_for_lstm -> Tokenizer (fit on Train ONLY) -> Sequence Conversion
         -> Pre-Padding -> Embedding -> LSTM -> Dropout -> Dense -> Softmax (18 classes)
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from src.evaluation.metrics_utils import (
    compute_classification_metrics,
    get_top_confused_pairs,
    plot_confusion_matrix,
    plot_training_history,
    save_json,
)
from src.preprocessing.text_cleaner import CLASS_NAMES, clean_text_for_lstm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"
LSTM_MODEL_DIR = PROJECT_ROOT / "models" / "lstm"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

RANDOM_SEED = 42
# Keep spaced stylometric punctuation (. , ! ? ; : " ( ) [ ]) as tokens instead of filtering them out
LSTM_TOKENIZER_FILTERS = "#$%&*+/<=>@\\^_`{|}~\t\n"


def build_lstm_tokenizer(vocab_size: int = 25000) -> Tokenizer:
    """Create a word-and-punctuation Tokenizer with an explicit <OOV> token."""
    return Tokenizer(
        num_words=vocab_size,
        oov_token="<OOV>",
        filters=LSTM_TOKENIZER_FILTERS,
        lower=True,
    )


def texts_to_padded_sequences(
    cleaned_texts: List[str],
    tokenizer: Tokenizer,
    max_len: int,
) -> np.ndarray:
    """
    Convert cleaned texts to integer token sequences and apply pre-padding.
    Note: `padding='pre'` places padding zeros on the left so the recurrent state
    does not decay across trailing zeros at the end of shorter passages.
    """
    seqs = tokenizer.texts_to_sequences(cleaned_texts)
    return pad_sequences(
        seqs,
        maxlen=max_len,
        padding="pre",
        truncating="post",
        dtype="int32",
    )


def build_lstm_model(
    vocab_size: int = 25000,
    max_len: int = 160,
    embed_dim: int = 128,
    lstm_units: int = 128,
    dense_units: int = 96,
    dropout_rate: float = 0.35,
    learning_rate: float = 1.5e-3,
    pool_sequences: bool = True,
    num_classes: int = len(CLASS_NAMES),
) -> tf.keras.Model:
    """
    Build the Embedding -> LSTM -> Dropout -> Dense -> Softmax architecture.
    When `pool_sequences=True`, `LSTM(return_sequences=True)` outputs hidden states across
    all timesteps and `GlobalMaxPooling1D` aggregates stylometric cues from opening, middle,
    and closing clauses before Dropout -> Dense -> Softmax.
    """
    layers = [
        tf.keras.layers.Input(shape=(max_len,), dtype="int32", name="token_ids"),
        tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim,
            name="token_embedding",
        ),
    ]
    if pool_sequences:
        layers.append(
            tf.keras.layers.SpatialDropout1D(0.20, name="embedding_dropout")
        )
        layers.append(
            tf.keras.layers.LSTM(
                lstm_units,
                return_sequences=True,
                name="lstm_layer",
            )
        )
        layers.append(
            tf.keras.layers.GlobalMaxPooling1D(name="temporal_max_pool")
        )
    else:
        layers.append(
            tf.keras.layers.LSTM(
                lstm_units,
                return_sequences=False,
                name="lstm_layer",
            )
        )

    layers.extend([
        tf.keras.layers.Dropout(dropout_rate, name="lstm_dropout"),
        tf.keras.layers.Dense(dense_units, activation="relu", name="dense_hidden"),
        tf.keras.layers.Dense(num_classes, activation="softmax", name="llm_softmax"),
    ])

    model = tf.keras.Sequential(layers, name="TextPrint_Sequence_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def predict_lstm_single_or_batch(
    texts: List[str],
    model: tf.keras.Model,
    tokenizer: Tokenizer,
    max_len: int,
) -> np.ndarray:
    """Clean raw texts using the exact LSTM pipeline and return class probability vectors."""
    cleaned = [clean_text_for_lstm(t) for t in texts]
    X_pad = texts_to_padded_sequences(cleaned, tokenizer, max_len=max_len)
    probs = model.predict(X_pad, batch_size=256, verbose=0)
    return probs


def run_lstm_training_pipeline() -> Dict[str, Any]:
    """
    Run structured LSTM hyperparameter experiments on the shared Train/Val splits,
    select the best configuration by Validation Macro F1, evaluate on Test, and save artifacts.
    """
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    LSTM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("[LSTM 1/4] Loading Train, Validation, and Test splits ...")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet")

    y_train = train_df["label_id"].to_numpy(dtype=np.int32)
    y_val = val_df["label_id"].to_numpy(dtype=np.int32)
    y_test = test_df["label_id"].to_numpy(dtype=np.int32)

    classes = np.arange(len(CLASS_NAMES))
    raw_cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    tempered_cw = np.sqrt(raw_cw).astype(np.float32)
    class_weight_map = {int(c): float(w) for c, w in zip(classes, tempered_cw)}

    train_texts = train_df["text_lstm"].tolist()
    val_texts = val_df["text_lstm"].tolist()
    test_texts = test_df["text_lstm"].tolist()

    experiment_configs = [
        {
            "name": "Exp 1: Baseline Final-State LSTM (15k, len=120)",
            "vocab_size": 15000,
            "max_len": 120,
            "embed_dim": 64,
            "lstm_units": 64,
            "dense_units": 64,
            "dropout_rate": 0.30,
            "learning_rate": 2e-3,
            "batch_size": 256,
            "max_epochs": 8,
            "pool_sequences": False,
            "use_class_weights": False,
        },
        {
            "name": "Exp 2: Pooled Sequence LSTM (20k, len=150)",
            "vocab_size": 20000,
            "max_len": 150,
            "embed_dim": 128,
            "lstm_units": 96,
            "dense_units": 96,
            "dropout_rate": 0.35,
            "learning_rate": 2e-3,
            "batch_size": 256,
            "max_epochs": 10,
            "pool_sequences": True,
            "use_class_weights": True,
        },
        {
            "name": "Exp 3: High-Capacity Sequence LSTM (25k, len=180)",
            "vocab_size": 25000,
            "max_len": 180,
            "embed_dim": 128,
            "lstm_units": 128,
            "dense_units": 128,
            "dropout_rate": 0.40,
            "learning_rate": 1.5e-3,
            "batch_size": 192,
            "max_epochs": 10,
            "pool_sequences": True,
            "use_class_weights": True,
        },
    ]

    experiment_results = []
    best_score = -1.0
    best_bundle = {}

    print("[LSTM 2/4] Running 3 LSTM hyperparameter experiments (Tokenizer fit on Train ONLY) ...")
    for cfg in experiment_configs:
        print(f"\n--- Running {cfg['name']} ---")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_SEED)

        t0 = time.perf_counter()
        tokenizer = build_lstm_tokenizer(vocab_size=cfg["vocab_size"])
        # Fit strictly on training texts only
        tokenizer.fit_on_texts(train_texts)

        X_train = texts_to_padded_sequences(train_texts, tokenizer, max_len=cfg["max_len"])
        X_val = texts_to_padded_sequences(val_texts, tokenizer, max_len=cfg["max_len"])

        model = build_lstm_model(
            vocab_size=cfg["vocab_size"],
            max_len=cfg["max_len"],
            embed_dim=cfg["embed_dim"],
            lstm_units=cfg["lstm_units"],
            dense_units=cfg["dense_units"],
            dropout_rate=cfg["dropout_rate"],
            learning_rate=cfg["learning_rate"],
            pool_sequences=cfg["pool_sequences"],
        )

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=1,
        )
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-4,
            verbose=0,
        )

        cw = class_weight_map if cfg["use_class_weights"] else None
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            batch_size=cfg["batch_size"],
            epochs=cfg["max_epochs"],
            class_weight=cw,
            callbacks=[early_stop, reduce_lr],
            verbose=2,
        )
        train_time = time.perf_counter() - t0

        val_probs = model.predict(X_val, batch_size=256, verbose=0)
        val_preds = np.argmax(val_probs, axis=1)
        val_metrics = compute_classification_metrics(y_val, val_preds, training_time_sec=train_time)

        exp_record = {
            "name": cfg["name"],
            "vocab_size": cfg["vocab_size"],
            "max_len": cfg["max_len"],
            "embed_dim": cfg["embed_dim"],
            "lstm_units": cfg["lstm_units"],
            "dense_units": cfg["dense_units"],
            "dropout_rate": cfg["dropout_rate"],
            "learning_rate": cfg["learning_rate"],
            "batch_size": cfg["batch_size"],
            "pool_sequences": cfg["pool_sequences"],
            "use_class_weights": cfg["use_class_weights"],
            "epochs_ran": len(history.history["loss"]),
            "training_time_sec": round(train_time, 2),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
        }
        experiment_results.append(exp_record)
        print(
            f"Result -> Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f} | Time: {train_time:.1f}s"
        )

        if val_metrics["macro_f1"] > best_score:
            best_score = val_metrics["macro_f1"]
            best_bundle = {
                "config": cfg,
                "exp_record": exp_record,
                "model": model,
                "tokenizer": tokenizer,
                "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
                "val_metrics": val_metrics,
                "training_time_sec": train_time,
            }

    best_cfg = best_bundle["config"]
    best_model: tf.keras.Model = best_bundle["model"]
    best_tokenizer: Tokenizer = best_bundle["tokenizer"]
    print(f"\n[LSTM 3/4] Selected Best LSTM: {best_cfg['name']} (Val Macro F1 = {best_score:.4f})")

    # Evaluate on held-out Test set
    t_inf0 = time.perf_counter()
    X_test = texts_to_padded_sequences(test_texts, best_tokenizer, max_len=best_cfg["max_len"])
    test_probs = best_model.predict(X_test, batch_size=256, verbose=0)
    test_preds = np.argmax(test_probs, axis=1)
    inference_time = time.perf_counter() - t_inf0

    test_metrics = compute_classification_metrics(
        y_test,
        test_preds,
        training_time_sec=best_bundle["training_time_sec"],
        inference_time_sec=inference_time,
    )
    test_metrics["top_confused_pairs"] = get_top_confused_pairs(
        np.array(test_metrics["confusion_matrix"]), CLASS_NAMES, top_k=12
    )

    unseen_mask = test_df["has_prompt_id"].to_numpy(dtype=bool)
    unseen_metrics = compute_classification_metrics(
        y_test[unseen_mask], test_preds[unseen_mask]
    )

    print(
        f"Test Accuracy: {test_metrics['accuracy']:.4f} | "
        f"Test Macro F1: {test_metrics['macro_f1']:.4f} | "
        f"Test Weighted F1: {test_metrics['weighted_f1']:.4f} | "
        f"Verified Unseen-Prompt Accuracy: {unseen_metrics['accuracy']:.4f}"
    )

    print("[LSTM 4/4] Saving trained LSTM model, Tokenizer, figures, and metrics ...")
    best_model.save(LSTM_MODEL_DIR / "lstm_model.keras")
    joblib.dump(best_tokenizer, LSTM_MODEL_DIR / "lstm_tokenizer.joblib")
    np.savez_compressed(
        METRICS_DIR / "lstm_test_predictions.npz",
        y_true=y_test,
        y_pred=test_preds,
        y_prob=test_probs.astype(np.float32),
    )

    lstm_config_out = {
        "selected_experiment": best_bundle["exp_record"],
        "max_len": best_cfg["max_len"],
        "vocab_size": best_cfg["vocab_size"],
        "total_unique_tokens_in_train": int(len(best_tokenizer.word_index)),
        "padding": "pre",
        "truncating": "post",
        "class_names": CLASS_NAMES,
        "random_seed": RANDOM_SEED,
    }
    save_json(lstm_config_out, LSTM_MODEL_DIR / "lstm_config.json")

    plot_training_history(
        best_bundle["history"],
        model_title=f"LSTM ({best_cfg['name']})",
        save_path=FIGURES_DIR / "lstm_training_curves.png",
    )
    plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]),
        CLASS_NAMES,
        title="LSTM Sequence Classifier — Test Confusion Matrix (Row Recall %)",
        save_path=FIGURES_DIR / "lstm_confusion_matrix.png",
        normalize=True,
    )

    exp_df = pd.DataFrame(experiment_results)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(exp_df))
    w = 0.35
    ax.bar(x - w / 2, exp_df["val_accuracy"], width=w, label="Val Accuracy", color="#7c3aed")
    ax.bar(x + w / 2, exp_df["val_macro_f1"], width=w, label="Val Macro F1", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(exp_df["name"], rotation=12, ha="right")
    ax.set_ylim(0, min(1.0, max(exp_df["val_accuracy"].max(), exp_df["val_macro_f1"].max()) + 0.15))
    ax.set_ylabel("Score")
    ax.set_title("LSTM Hyperparameter Experiments (Validation Split)", fontweight="bold")
    ax.legend()
    for i, row in exp_df.iterrows():
        ax.text(i - w / 2, row["val_accuracy"] + 0.01, f"{row['val_accuracy']:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, row["val_macro_f1"] + 0.01, f"{row['val_macro_f1']:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "lstm_hyperparameter_comparison.png", dpi=160)
    plt.close(fig)

    full_output = {
        "model_type": "Long Short-Term Memory (LSTM)",
        "selected_config": best_bundle["exp_record"],
        "experiments": experiment_results,
        "history": best_bundle["history"],
        "val_summary": {
            "accuracy": best_bundle["val_metrics"]["accuracy"],
            "macro_f1": best_bundle["val_metrics"]["macro_f1"],
            "weighted_f1": best_bundle["val_metrics"]["weighted_f1"],
        },
        "test_metrics": test_metrics,
        "verified_unseen_prompt_test_summary": {
            "num_samples": unseen_metrics["num_samples"],
            "accuracy": unseen_metrics["accuracy"],
            "macro_f1": unseen_metrics["macro_f1"],
            "weighted_f1": unseen_metrics["weighted_f1"],
        },
    }
    save_json(full_output, METRICS_DIR / "lstm_metrics.json")
    return full_output


if __name__ == "__main__":
    run_lstm_training_pipeline()
