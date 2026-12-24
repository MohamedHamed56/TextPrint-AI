"""
Dataset cleaning, leakage-aware splitting, and EDA summary builder (Member 1).

Key steps implemented:
1. Reads the unmodified raw Kaggle dataset (`dataset/raw/ntl_open_pool.parquet` and `prompts.parquet`).
2. Audits missing values, colliding row IDs (859 duplicate `id` strings from appended v23 sources),
   exact/normalized text duplicates, and truncated API outputs (< 15 words).
3. Assigns a unique `record_id` and filters out truncated fragments (< 15 words).
4. Builds a prompt grouping key (`split_group`) from `prompt_canon` and `prompt_group` so that
   passages generated from the same prompt never leak across Train, Validation, and Test splits.
5. Draws a documented, reproducible 15% stratified-group subset (seed = 42, ~72,350 passages across
   all 18 LLM classes) suitable for CPU training on a student Windows 11 laptop while preserving
   the natural class distribution and imbalance.
6. Splits into 70% Train / 15% Validation / 15% Test using `StratifiedGroupKFold`, verifies zero
   prompt leakage across splits, saves processed files, and exports EDA charts and metrics.
"""

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold

from src.preprocessing.text_cleaner import (
    CLASS_NAMES,
    ID_TO_MODEL,
    MODEL_TO_ID,
    MODEL_TO_LAB,
    clean_text_for_lstm,
    clean_text_for_nn,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

RANDOM_SEED = 42
MIN_WORDS = 15
# 15% group-sampled subset (~72,350 rows -> ~50.6k train, ~10.8k val, ~10.8k test)
# selected via 20-fold StratifiedGroupKFold (taking 3 folds = 15%).
SUBSET_NUM_FOLDS = 20
SUBSET_KEEP_FOLDS = 3


def build_split_group(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Construct a leakage-prevention group identifier for each row.
    Priority:
      1. `prompt_canon` (exact canonical prompt hash, available on 69.4% of rows)
      2. `prompt_group` (prompt cluster ID, available on an additional 3.5% of rows)
      3. Unique row fallback (`unlinked_<row_idx>`) when no prompt metadata exists.
    Also returns a boolean mask `has_prompt_id` indicating rows with verified prompt metadata.
    """
    pc = df["prompt_canon"].fillna("").astype(str).str.strip()
    pg = df["prompt_group"].fillna("").astype(str).str.strip()

    has_pc = pc != ""
    # Note: `prompt_group` uses `<source>:<file>:<local_prompt_id>`. Rows ending with `:` have
    # an empty local_prompt_id (lumping thousands of unlinked rows from one file together),
    # so we only treat `prompt_group` as valid when `<local_prompt_id>` is non-empty.
    has_pg = (~has_pc) & (pg != "") & (~pg.str.endswith(":"))
    has_prompt_id = has_pc | has_pg

    fallback = pd.Series(
        [f"unlinked_{i}" for i in range(len(df))],
        index=df.index,
        dtype="object",
    )
    split_group = np.where(
        has_pc,
        "pc:" + pc,
        np.where(has_pg, "pg:" + pg, fallback),
    )
    return pd.Series(split_group, index=df.index), has_prompt_id


def generate_eda_figures(
    raw_df: pd.DataFrame,
    clean_full_df: pd.DataFrame,
    subset_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Create and save clear EDA visualizations in `results/figures/`."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    # 1. Class distribution across all 18 LLM models (Full Cleaned Pool vs Working Subset)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    order = clean_full_df["model"].value_counts().index.tolist()
    lab_palette = {
        "openai": "#10a37f",
        "anthropic": "#d97757",
        "google": "#4285f4",
        "zai": "#7c4dff",
        "moonshot": "#00acc1",
        "qwen": "#ff7043",
    }

    full_counts = clean_full_df["model"].value_counts().reindex(order)
    colors = [lab_palette.get(MODEL_TO_LAB[m], "#555555") for m in order]
    axes[0].barh(order[::-1], full_counts.values[::-1], color=colors[::-1])
    axes[0].set_title(f"Full Cleaned Pool ({len(clean_full_df):,} Passages)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Passages")

    sub_counts = subset_df["model"].value_counts().reindex(order)
    axes[1].barh(order[::-1], sub_counts.values[::-1], color=colors[::-1])
    axes[1].set_title(f"Reproducible 15% Modeling Subset ({len(subset_df):,} Passages)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Passages")

    # Custom legend by AI Lab
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in lab_palette.values()]
    fig.legend(handles, [k.upper() for k in lab_palette.keys()], loc="upper center", ncol=6, frameon=True)
    plt.suptitle("LLM Class Distribution Preserved Across Full Pool and Working Subset", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(FIGURES_DIR / "eda_class_distribution.png", dpi=160)
    plt.close(fig)

    # 2. AI Lab distribution & Split stratification verification
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    lab_counts = subset_df["lab"].value_counts()
    axes[0].bar(
        lab_counts.index,
        lab_counts.values,
        color=[lab_palette.get(l, "#666") for l in lab_counts.index],
    )
    axes[0].set_title("Passages by AI Lab (Working Subset)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Passage Count")
    axes[0].tick_params(axis="x", rotation=20)

    split_props = pd.DataFrame({
        "Train (70%)": train_df["model"].value_counts(normalize=True).reindex(CLASS_NAMES) * 100,
        "Val (15%)": val_df["model"].value_counts(normalize=True).reindex(CLASS_NAMES) * 100,
        "Test (15%)": test_df["model"].value_counts(normalize=True).reindex(CLASS_NAMES) * 100,
    })
    split_props.plot(kind="bar", ax=axes[1], width=0.82)
    axes[1].set_title("Class Percentage Across Train / Val / Test Splits", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Share of Split (%)")
    axes[1].tick_params(axis="x", rotation=65, labelsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_split_and_lab_distribution.png", dpi=160)
    plt.close(fig)

    # 3. Text Length Distributions (Word Count Histogram & Per-Lab Boxplot)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].hist(subset_df["word_count"], bins=45, color="#3b82f6", edgecolor="white", alpha=0.85)
    axes[0].axvline(subset_df["word_count"].median(), color="#dc2626", linestyle="--", linewidth=1.8,
                    label=f"Median = {int(subset_df['word_count'].median())} words")
    axes[0].axvline(160, color="#16a34a", linestyle=":", linewidth=2.0,
                    label="LSTM max_len = 160")
    axes[0].set_title("Passage Word Count Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Words per Passage")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    sns.boxplot(
        data=subset_df,
        x="lab",
        y="word_count",
        hue="lab",
        palette=lab_palette,
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Passage Word Count by AI Lab (Outliers Hidden)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("AI Lab")
    axes[1].set_ylabel("Word Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_text_length_distribution.png", dpi=160)
    plt.close(fig)

    # 4. Prompt metadata coverage & top contributing sources
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    prompt_cov = pd.Series({
        "Canonical Prompt ID\n(prompt_canon)": int((clean_full_df["prompt_canon"].fillna("").str.strip() != "").sum()),
        "Valid Prompt Group Only\n(prompt_group)": int(((clean_full_df["prompt_canon"].fillna("").str.strip() == "") & clean_full_df["has_prompt_id"]).sum()),
        "No Prompt ID\n(Unlinked Source Rows)": int((~clean_full_df["has_prompt_id"]).sum()),
    })
    axes[0].pie(
        prompt_cov.values,
        labels=prompt_cov.index,
        autopct="%1.1f%%",
        colors=["#2563eb", "#60a5fa", "#cbd5e1"],
        startangle=130,
    )
    axes[0].set_title("Prompt Metadata Coverage (Leakage Audit)", fontsize=12, fontweight="bold")

    top_sources = clean_full_df["source_dataset"].value_counts().head(10)
    short_names = [s.split("/")[-1][:28] for s in top_sources.index]
    axes[1].barh(short_names[::-1], top_sources.values[::-1], color="#4f46e5")
    axes[1].set_title("Top 10 Contributing Sources (Out of 87)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Passages in Full Pool")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_prompt_and_source_analysis.png", dpi=160)
    plt.close(fig)


def run_dataset_pipeline() -> Dict:
    """Execute the full Phase 1 cleaning, group-based subsetting, and Train/Val/Test split."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    raw_parquet = RAW_DIR / "ntl_open_pool.parquet"
    prompts_parquet = RAW_DIR / "prompts.parquet"
    if not raw_parquet.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_parquet}")

    print(f"[1/6] Loading raw dataset from {raw_parquet} ...")
    raw_df = pd.read_parquet(raw_parquet)
    prompts_df = pd.read_parquet(prompts_parquet) if prompts_parquet.exists() else pd.DataFrame()
    raw_row_count = len(raw_df)

    # Audit raw anomalies before cleaning
    null_counts = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns if raw_df[col].isna().sum() > 0}
    raw_id_duplicates = int(raw_df["id"].duplicated().sum())
    exact_text_duplicates = int(raw_df["text"].duplicated().sum())
    norm_text = raw_df["text"].fillna("").astype(str).str.strip().str.lower()
    norm_text_duplicates = int(norm_text.duplicated().sum())

    print(f"[2/6] Auditing and cleaning {raw_row_count:,} passages ...")
    df = raw_df[
        [
            "id",
            "text",
            "model",
            "lab",
            "source_dataset",
            "source_license",
            "prompt_canon",
            "prompt_group",
            "panel_labels",
            "flag_kb_proxy",
        ]
    ].copy()

    # Fix colliding local IDs across appended sources without discarding distinct passages
    df["record_id"] = [f"rec_{i:06d}" for i in range(len(df))]

    # Compute actual word & character lengths on raw text
    df["char_count"] = df["text"].astype(str).str.len()
    df["word_count"] = df["text"].astype(str).str.split().str.len()

    # Filter exact normalized text duplicates (if any) and truncated <15-word API fragments
    df["_norm_text"] = norm_text
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_norm_text"], keep="first").drop(columns=["_norm_text"])
    removed_text_dups = before_dedup - len(df)

    short_mask = df["word_count"] < MIN_WORDS
    removed_short_rows = int(short_mask.sum())
    df = df[~short_mask].reset_index(drop=True)

    # Verify target labels match canonical 18 classes
    unknown_labels = set(df["model"].unique()) - set(CLASS_NAMES)
    if unknown_labels:
        raise ValueError(f"Unexpected model labels found: {unknown_labels}")
    df["label_id"] = df["model"].map(MODEL_TO_ID).astype(np.int32)

    # Build prompt group identifier to prevent prompt leakage across splits
    df["split_group"], df["has_prompt_id"] = build_split_group(df)

    # Check single-model sources for documentation
    src_model_nunique = df.groupby("source_dataset")["model"].nunique()
    single_model_sources = src_model_nunique[src_model_nunique == 1].index.tolist()
    single_model_source_rows = int(df["source_dataset"].isin(single_model_sources).sum())

    print(f"[3/6] Drawing reproducible 15% prompt-grouped subset (seed={RANDOM_SEED}) ...")
    sgkf_subset = StratifiedGroupKFold(
        n_splits=SUBSET_NUM_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    selected_indices = []
    for fold_idx, (_, val_idx) in enumerate(sgkf_subset.split(df, df["label_id"], df["split_group"])):
        if fold_idx < SUBSET_KEEP_FOLDS:
            selected_indices.append(val_idx)
    subset_idx = np.sort(np.concatenate(selected_indices))
    subset_df = df.iloc[subset_idx].reset_index(drop=True)

    print(f"[4/6] Cleaning text separately for NN (TF-IDF) and LSTM (Tokenization) on {len(subset_df):,} rows ...")
    subset_df["text_nn"] = [clean_text_for_nn(t) for t in subset_df["text"]]
    subset_df["text_lstm"] = [clean_text_for_lstm(t) for t in subset_df["text"]]

    print("[5/6] Creating 70% Train / 15% Val / 15% Test prompt-grouped splits ...")
    # Use 20-fold StratifiedGroupKFold on subset_df:
    # folds 0..2 (3/20 = 15%) -> Test, folds 3..5 (3/20 = 15%) -> Validation, folds 6..19 (14/20 = 70%) -> Train
    sgkf_split = StratifiedGroupKFold(
        n_splits=20,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    fold_assignments = np.zeros(len(subset_df), dtype=np.int32)
    for fold_idx, (_, fold_rows) in enumerate(
        sgkf_split.split(subset_df, subset_df["label_id"], subset_df["split_group"])
    ):
        fold_assignments[fold_rows] = fold_idx

    test_df = subset_df[np.isin(fold_assignments, [0, 1, 2])].reset_index(drop=True)
    val_df = subset_df[np.isin(fold_assignments, [3, 4, 5])].reset_index(drop=True)
    train_df = subset_df[fold_assignments >= 6].reset_index(drop=True)

    # Strictly verify ZERO split_group or prompt_canon overlap across Train, Val, and Test
    train_groups = set(train_df["split_group"])
    val_groups = set(val_df["split_group"])
    test_groups = set(test_df["split_group"])
    assert len(train_groups & val_groups) == 0, "Prompt group leakage between Train and Val!"
    assert len(train_groups & test_groups) == 0, "Prompt group leakage between Train and Test!"
    assert len(val_groups & test_groups) == 0, "Prompt group leakage between Val and Test!"

    train_pc = set(train_df["prompt_canon"].replace("", np.nan).dropna())
    val_pc = set(val_df["prompt_canon"].replace("", np.nan).dropna())
    test_pc = set(test_df["prompt_canon"].replace("", np.nan).dropna())
    assert len(train_pc & test_pc) == 0, "Canonical prompt leakage between Train and Test!"
    assert len(train_pc & val_pc) == 0, "Canonical prompt leakage between Train and Val!"

    # Save processed dataset, label mapping, and splits
    subset_df.to_parquet(PROCESSED_DIR / "cleaned_subset.parquet", index=False)
    train_df.to_parquet(SPLITS_DIR / "train.parquet", index=False)
    val_df.to_parquet(SPLITS_DIR / "val.parquet", index=False)
    test_df.to_parquet(SPLITS_DIR / "test.parquet", index=False)

    label_mapping = {
        "class_names": CLASS_NAMES,
        "model_to_id": MODEL_TO_ID,
        "id_to_model": {str(k): v for k, v in ID_TO_MODEL.items()},
        "model_to_lab": MODEL_TO_LAB,
    }
    with open(PROCESSED_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(label_mapping, f, indent=2)

    print("[6/6] Generating EDA figures and saving dataset statistics ...")
    generate_eda_figures(raw_df, df, subset_df, train_df, val_df, test_df)

    stats = {
        "dataset_name": "Name That LLM — Open Pool (v23)",
        "kaggle_slug": "crtproduction/name-that-llm-open-pool",
        "random_seed": RANDOM_SEED,
        "raw_rows": raw_row_count,
        "raw_columns": int(raw_df.shape[1]),
        "prompts_table_rows": int(len(prompts_df)),
        "num_classes": len(CLASS_NAMES),
        "num_labs": len(set(MODEL_TO_LAB.values())),
        "num_sources": int(raw_df["source_dataset"].nunique()),
        "null_columns_in_raw": null_counts,
        "raw_duplicate_ids_fixed": raw_id_duplicates,
        "raw_exact_text_duplicates": exact_text_duplicates,
        "raw_normalized_text_duplicates_removed": removed_text_dups,
        "truncated_under_15_words_removed": removed_short_rows,
        "cleaned_full_rows": int(len(df)),
        "single_model_sources": single_model_sources,
        "single_model_source_rows_full": single_model_source_rows,
        "prompt_canon_coverage_pct": round(float((df["prompt_canon"].str.strip() != "").mean() * 100), 2),
        "any_prompt_id_coverage_pct": round(float(df["has_prompt_id"].mean() * 100), 2),
        "subset_fraction": SUBSET_KEEP_FOLDS / SUBSET_NUM_FOLDS,
        "subset_rows": int(len(subset_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "test_verified_unseen_prompt_rows": int(test_df["has_prompt_id"].sum()),
        "prompt_overlap_train_val": int(len(train_pc & val_pc)),
        "prompt_overlap_train_test": int(len(train_pc & test_pc)),
        "prompt_overlap_val_test": int(len(val_pc & test_pc)),
        "word_count_stats_subset": {
            "min": int(subset_df["word_count"].min()),
            "p25": float(subset_df["word_count"].quantile(0.25)),
            "median": float(subset_df["word_count"].median()),
            "mean": round(float(subset_df["word_count"].mean()), 2),
            "p75": float(subset_df["word_count"].quantile(0.75)),
            "p95": float(subset_df["word_count"].quantile(0.95)),
            "max": int(subset_df["word_count"].max()),
        },
        "char_count_stats_subset": {
            "min": int(subset_df["char_count"].min()),
            "median": float(subset_df["char_count"].median()),
            "mean": round(float(subset_df["char_count"].mean()), 2),
            "max": int(subset_df["char_count"].max()),
        },
        "full_class_counts": df["model"].value_counts().reindex(CLASS_NAMES).astype(int).to_dict(),
        "subset_class_counts": subset_df["model"].value_counts().reindex(CLASS_NAMES).astype(int).to_dict(),
        "train_class_counts": train_df["model"].value_counts().reindex(CLASS_NAMES).astype(int).to_dict(),
        "val_class_counts": val_df["model"].value_counts().reindex(CLASS_NAMES).astype(int).to_dict(),
        "test_class_counts": test_df["model"].value_counts().reindex(CLASS_NAMES).astype(int).to_dict(),
        "lab_counts_subset": subset_df["lab"].value_counts().astype(int).to_dict(),
    }

    with open(METRICS_DIR / "dataset_eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    with open(PROCESSED_DIR / "full_dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"Done! Subset={len(subset_df):,} | Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,} "
        f"| Prompt overlap Train/Test = {len(train_pc & test_pc)}"
    )
    return stats


if __name__ == "__main__":
    run_dataset_pipeline()
