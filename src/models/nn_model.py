"""
Feedforward Neural Network (FFNN) with TF-IDF features for TextPrint AI (Member 2).

Pipeline:
Raw Text -> clean_text_for_nn -> TF-IDF Vectorizer (fit on Train only)
         -> Dense Hidden Layers + Activation + L2 + Dropout -> Softmax (18 classes)
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_class_weight

from src.evaluation.metrics_utils import (
    compute_classification_metrics,
    get_top_confused_pairs,
    plot_confusion_matrix,
    plot_training_history,
    save_json,
)
from src.preprocessing.text_cleaner import CLASS_NAMES, clean_text_for_nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"
NN_MODEL_DIR = PROJECT_ROOT / "models" / "nn"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

RANDOM_SEED = 42


class SparseTfidfDataset(tf.keras.utils.PyDataset):
    """
    Memory-efficient mini-batch feeder that converts sparse TF-IDF rows to dense
    float32 arrays on the fly (keeping RAM usage under 100 MB instead of >6 GB).
    """

    def __init__(
        self,
        X_sparse: sparse.csr_matrix,
        y: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
        batch_size: int = 256,
        shuffle: bool = False,
        seed: int = RANDOM_SEED,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.X = X_sparse
        self.y = y
        self.sample_weights = sample_weights
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(self.X.shape[0])
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(self.X.shape[0] / self.batch_size))

    def __getitem__(self, idx: int):
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        X_batch = self.X[batch_idx].toarray().astype(np.float32)
        if self.y is None:
            return X_batch
        y_batch = self.y[batch_idx]
        if self.sample_weights is not None:
            w_batch = self.sample_weights[batch_idx]
            return X_batch, y_batch, w_batch
        return X_batch, y_batch

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


def build_tfidf_vectorizer(
    max_features: int = 25000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 3,
) -> TfidfVectorizer:
    """Create a scikit-learn TF-IDF vectorizer with sublinear term-frequency scaling."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=0.95,
        sublinear_tf=True,
         token_pattern=r"(?u)\b\w[\w'-]*\b",
        dtype=np.float32,
    )


def build_ffnn_model(
    input_dim: int,
    num_classes: int = len(CLASS_NAMES),
    hidden_units: Tuple[int, ...] = (256, 128),
    activation: str = "relu",
    dropout_rate: float = 0.4,
    l2_reg: float = 1e-5,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build a Feedforward Neural Network (MLP) for multi-class LLM classification.
    """
    layers = [tf.keras.layers.Input(shape=(input_dim,), name="tfidf_input")]
    for layer_idx, units in enumerate(hidden_units, start=1):
        layers.append(
            tf.keras.layers.Dense(
                units,
                activation=activation,
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
                name=f"dense_{layer_idx}",
            )
        )
        layers.append(tf.keras.layers.Dropout(dropout_rate, name=f"dropout_{layer_idx}"))

    layers.append(
        tf.keras.layers.Dense(num_classes, activation="softmax", name="llm_softmax")
    )
    model = tf.keras.Sequential(layers, name="TextPrint_TFIDF_FFNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def predict_nn_single_or_batch(
    texts: List[str],
    model: tf.keras.Model,
    vectorizer: TfidfVectorizer,
) -> np.ndarray:
    """Clean raw texts using the exact NN pipeline and return class probability vectors."""
    cleaned = [clean_text_for_nn(t) for t in texts]
    X_vec = vectorizer.transform(cleaned)
    ds = SparseTfidfDataset(X_vec, batch_size=512, shuffle=False)
    probs = model.predict(ds, verbose=0)
    return probs


def run_nn_training_pipeline() -> Dict[str, Any]:
    """
    Run structured FFNN hyperparameter experiments on the shared Train/Val splits,
    select the best configuration by Validation Macro F1, evaluate on Test, and save artifacts.
    """
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    NN_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("[NN 1/4] Loading Train, Validation, and Test splits ...")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet")

    y_train = train_df["label_id"].to_numpy(dtype=np.int32)
    y_val = val_df["label_id"].to_numpy(dtype=np.int32)
    y_test = test_df["label_id"].to_numpy(dtype=np.int32)

    # Compute dampened balanced sample weights (sqrt of inverse-frequency ratio)
    # so minority models like qwen3.8-max receive stronger gradient signal without
    # over-penalizing frequent models.
    classes = np.arange(len(CLASS_NAMES))
    raw_cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    tempered_cw = np.sqrt(raw_cw).astype(np.float32)
    class_weight_map = {int(c): float(w) for c, w in zip(classes, tempered_cw)}
    train_sample_weights = tempered_cw[y_train]

    experiment_configs = [
        {
            "name": "Exp 1: Baseline Unigram NN",
            "max_features": 15000,
            "ngram_range": (1, 1),
            "hidden_units": (128,),
            "activation": "relu",
            "dropout_rate": 0.30,
            "l2_reg": 1e-5,
            "learning_rate": 1e-3,
            "batch_size": 256,
            "max_epochs": 14,
            "use_class_weights": False,
        },
        {
            "name": "Exp 2: Bigram 2-Layer ReLU NN (Balanced)",
            "max_features": 25000,
            "ngram_range": (1, 2),
            "hidden_units": (256, 128),
            "activation": "relu",
            "dropout_rate": 0.40,
            "l2_reg": 2e-5,
            "learning_rate": 1e-3,
            "batch_size": 256,
            "max_epochs": 16,
            "use_class_weights": True,
        },
        {
            "name": "Exp 3: Bigram 2-Layer ELU NN (30k Vocab)",
            "max_features": 30000,
            "ngram_range": (1, 2),
            "hidden_units": (384, 192),
            "activation": "elu",
            "dropout_rate": 0.45,
            "l2_reg": 2e-5,
            "learning_rate": 7e-4,
            "batch_size": 128,
            "max_epochs": 16,
            "use_class_weights": True,
        },
    ]

    experiment_results = []
    best_score = -1.0
    best_bundle = {}

    print("[NN 2/4] Running 3 hyperparameter experiments (TF-IDF fit on Train ONLY) ...")
    for cfg in experiment_configs:
        print(f"\n--- Running {cfg['name']} ---")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_SEED)

        t0 = time.perf_counter()
        vectorizer = build_tfidf_vectorizer(
            max_features=cfg["max_features"],
            ngram_range=cfg["ngram_range"],
        )
        # Fit strictly on training passages only to prevent vocabulary/IDF data leakage
        X_train = vectorizer.fit_transform(train_df["text_nn"])
        X_val = vectorizer.transform(val_df["text_nn"])

        sw = train_sample_weights if cfg["use_class_weights"] else None
        train_ds = SparseTfidfDataset(
            X_train, y_train, sample_weights=sw, batch_size=cfg["batch_size"], shuffle=True
        )
        val_ds = SparseTfidfDataset(X_val, y_val, batch_size=512, shuffle=False)

        model = build_ffnn_model(
            input_dim=X_train.shape[1],
            hidden_units=cfg["hidden_units"],
            activation=cfg["activation"],
            dropout_rate=cfg["dropout_rate"],
            l2_reg=cfg["l2_reg"],
            learning_rate=cfg["learning_rate"],
        )

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        )
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-5,
            verbose=0,
        )

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg["max_epochs"],
            callbacks=[early_stop, reduce_lr],
            verbose=2,
        )
        train_time = time.perf_counter() - t0

        val_pred_ds = SparseTfidfDataset(X_val, batch_size=512, shuffle=False)
        val_probs = model.predict(val_pred_ds, verbose=0)
        val_preds = np.argmax(val_probs, axis=1)
        val_metrics = compute_classification_metrics(y_val, val_preds, training_time_sec=train_time)

        exp_record = {
            "name": cfg["name"],
            "max_features": cfg["max_features"],
            "ngram_range": list(cfg["ngram_range"]),
            "hidden_units": list(cfg["hidden_units"]),
            "activation": cfg["activation"],
            "dropout_rate": cfg["dropout_rate"],
            "l2_reg": cfg["l2_reg"],
            "learning_rate": cfg["learning_rate"],
            "batch_size": cfg["batch_size"],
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
                "vectorizer": vectorizer,
                "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
                "val_metrics": val_metrics,
                "training_time_sec": train_time,
            }

    best_cfg = best_bundle["config"]
    best_model: tf.keras.Model = best_bundle["model"]
    best_vectorizer: TfidfVectorizer = best_bundle["vectorizer"]
    print(f"\n[NN 3/4] Selected Best FFNN: {best_cfg['name']} (Val Macro F1 = {best_score:.4f})")

    # Evaluate on held-out Test set
    t_inf0 = time.perf_counter()
    X_test = best_vectorizer.transform(test_df["text_nn"])
    test_ds = SparseTfidfDataset(X_test, batch_size=512, shuffle=False)
    test_probs = best_model.predict(test_ds, verbose=0)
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

    # Also evaluate strictly on verified unseen-prompt Test rows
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

    print("[NN 4/4] Saving trained NN model, TF-IDF vectorizer, figures, and metrics ...")
    best_model.save(NN_MODEL_DIR / "nn_model.keras")
    joblib.dump(best_vectorizer, NN_MODEL_DIR / "tfidf_vectorizer.joblib")
    # Save test predictions & probabilities for Member 4 head-to-head research analysis
    np.savez_compressed(
        METRICS_DIR / "nn_test_predictions.npz",
        y_true=y_test,
        y_pred=test_preds,
        y_prob=test_probs.astype(np.float32),
    )

    nn_config_out = {
        "selected_experiment": best_bundle["exp_record"],
        "class_names": CLASS_NAMES,
        "class_weight_map": class_weight_map,
        "vocab_size_actual": int(len(best_vectorizer.vocabulary_)),
        "random_seed": RANDOM_SEED,
    }
    save_json(nn_config_out, NN_MODEL_DIR / "nn_config.json")

    # Plot training curves, confusion matrix, and hyperparameter comparison bar chart
    plot_training_history(
        best_bundle["history"],
        model_title=f"Feedforward NN ({best_cfg['name']})",
        save_path=FIGURES_DIR / "nn_training_curves.png",
    )
    plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]),
        CLASS_NAMES,
        title="Feedforward Neural Network (TF-IDF) — Test Confusion Matrix (Row Recall %)",
        save_path=FIGURES_DIR / "nn_confusion_matrix.png",
        normalize=True,
    )

    exp_df = pd.DataFrame(experiment_results)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(exp_df))
    w = 0.35
    ax.bar(x - w / 2, exp_df["val_accuracy"], width=w, label="Val Accuracy", color="#2563eb")
    ax.bar(x + w / 2, exp_df["val_macro_f1"], width=w, label="Val Macro F1", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(exp_df["name"], rotation=12, ha="right")
    ax.set_ylim(0, min(1.0, max(exp_df["val_accuracy"].max(), exp_df["val_macro_f1"].max()) + 0.15))
    ax.set_ylabel("Score")
    ax.set_title("Feedforward NN Hyperparameter Experiments (Validation Split)", fontweight="bold")
    ax.legend()
    for i, row in exp_df.iterrows():
        ax.text(i - w / 2, row["val_accuracy"] + 0.01, f"{row['val_accuracy']:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, row["val_macro_f1"] + 0.01, f"{row['val_macro_f1']:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "nn_hyperparameter_comparison.png", dpi=160)
    plt.close(fig)

    full_output = {
        "model_type": "Feedforward Neural Network (TF-IDF)",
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
    save_json(full_output, METRICS_DIR / "nn_metrics.json")
    return full_output


if __name__ == "__main__":
    run_nn_training_pipeline()
