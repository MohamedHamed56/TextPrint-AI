"""
Page 4 — Dataset Analysis (EDA & Split Integrity)
Author Role: Member 1 & Member 5
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.app_helpers import (
    FIGURES_DIR,
    METRICS_DIR,
    load_json_if_exists,
    load_sample_test_passages,
)
from src.preprocessing.text_cleaner import CLASS_NAMES, MODEL_TO_LAB

st.set_page_config(page_title="Dataset Analysis | TextPrint AI", page_icon="📚", layout="wide")

st.title("📚 Dataset Analysis — Name That LLM (Open Pool v23)")

eda_stats = load_json_if_exists(METRICS_DIR / "dataset_eda_stats.json")
if eda_stats is None:
    st.warning("Dataset statistics file not found. Please run `python -m src.preprocessing.dataset_builder` first.")
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Raw Kaggle Pool", f"{eda_stats['raw_rows']:,}")
c2.metric("Cleaned Pool (>=15w)", f"{eda_stats['cleaned_full_rows']:,}")
c3.metric("15% Modeling Subset", f"{eda_stats['subset_rows']:,}")
c4.metric("LLM Classes / Labs", f"{eda_stats['num_classes']} / {eda_stats['num_labs']}")
c5.metric("Train-Test Prompt Overlap", f"{eda_stats['prompt_overlap_train_test']}")

st.markdown(
    f"""
### Data Quality & Leakage Prevention Summary
- **Primary Source:** Kaggle dataset `crtproduction/name-that-llm-open-pool` ({eda_stats['num_sources']} contributing sources, {eda_stats['prompts_table_rows']:,} canonical prompts).
- **ID Collision Fix:** Resolved **{eda_stats['raw_duplicate_ids_fixed']}** duplicate row IDs caused by local integer indexing in appended v23 sources without discarding valid passages.
- **Truncated Fragment Filtering:** Removed **{eda_stats['truncated_under_15_words_removed']}** cut-off fragments shorter than 15 words; verified **{eda_stats['raw_exact_text_duplicates']}** exact text duplicates.
- **Prompt-Grouped Splitting:** Using `StratifiedGroupKFold` on canonical prompt groups (`{eda_stats['any_prompt_id_coverage_pct']}%` prompt-ID coverage), the working dataset was partitioned into **Train ({eda_stats['train_rows']:,})**, **Validation ({eda_stats['val_rows']:,})**, and **Test ({eda_stats['test_rows']:,})** with **0 shared prompts** across splits.
"""
)

st.divider()

st.subheader("Exploratory Data Analysis Visualizations")
fig_grid_1, fig_grid_2 = st.columns(2)
with fig_grid_1:
    if (FIGURES_DIR / "eda_class_distribution.png").exists():
        st.image(str(FIGURES_DIR / "eda_class_distribution.png"), width="stretch")
    if (FIGURES_DIR / "eda_text_length_distribution.png").exists():
        st.image(str(FIGURES_DIR / "eda_text_length_distribution.png"), width="stretch")

with fig_grid_2:
    if (FIGURES_DIR / "eda_split_and_lab_distribution.png").exists():
        st.image(str(FIGURES_DIR / "eda_split_and_lab_distribution.png"), width="stretch")
    if (FIGURES_DIR / "eda_prompt_and_source_analysis.png").exists():
        st.image(str(FIGURES_DIR / "eda_prompt_and_source_analysis.png"), width="stretch")

st.divider()

col_tbl, col_len = st.columns([2, 1])

with col_tbl:
    st.subheader("Per-Class Counts Across Full Pool & Splits")
    cls_rows = []
    for cname in CLASS_NAMES:
        cls_rows.append({
            "LLM Class": cname,
            "AI Lab": MODEL_TO_LAB[cname],
            "Full Cleaned Pool": eda_stats["full_class_counts"][cname],
            "15% Subset": eda_stats["subset_class_counts"][cname],
            "Train (70%)": eda_stats["train_class_counts"][cname],
            "Val (15%)": eda_stats["val_class_counts"][cname],
            "Test (15%)": eda_stats["test_class_counts"][cname],
        })
    st.dataframe(pd.DataFrame(cls_rows), width="stretch", hide_index=True)

with col_len:
    st.subheader("Passage Length Statistics (Subset)")
    wc = eda_stats["word_count_stats_subset"]
    cc = eda_stats["char_count_stats_subset"]
    stats_tbl = pd.DataFrame([
        {"Metric": "Minimum Words", "Value": wc["min"]},
        {"Metric": "25th Percentile Words", "Value": wc["p25"]},
        {"Metric": "Median Words", "Value": wc["median"]},
        {"Metric": "Mean Words", "Value": wc["mean"]},
        {"Metric": "75th Percentile Words", "Value": wc["p75"]},
        {"Metric": "95th Percentile Words", "Value": wc["p95"]},
        {"Metric": "Maximum Words", "Value": wc["max"]},
        {"Metric": "Median Characters", "Value": cc["median"]},
        {"Metric": "Mean Characters", "Value": cc["mean"]},
    ])
    st.dataframe(stats_tbl, width="stretch", hide_index=True)

samples_df = load_sample_test_passages(per_class=1)
if samples_df is not None:
    st.subheader("Sample Passages Browser (1 Example per LLM Class)")
    chosen_cls = st.selectbox("Inspect sample passage from class:", CLASS_NAMES)
    row = samples_df[samples_df["model"] == chosen_cls].iloc[0]
    st.markdown(f"**Model:** `{row['model']}` | **AI Lab:** `{row['lab']}` | **Word Count:** `{row['word_count']}`")
    st.write(row["text"])
