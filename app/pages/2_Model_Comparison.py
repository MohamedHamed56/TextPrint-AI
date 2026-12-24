"""
Page 3 — Model Comparison (NN vs LSTM Experimental Evaluation)
Author Role: Member 4 & Member 5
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

from utils.app_helpers import FIGURES_DIR, METRICS_DIR, load_json_if_exists

st.set_page_config(page_title="Model Comparison | TextPrint AI", page_icon="📊", layout="wide")

st.title("📊 Experimental Evaluation — Feedforward NN vs Sequence LSTM")
st.markdown(
    "Both Deep Learning architectures were trained and evaluated on the **exact same leakage-free "
    "Train (50,640) / Validation (10,845) / Test (10,863)** partitions across all 18 LLM classes."
)

nn_metrics = load_json_if_exists(METRICS_DIR / "nn_metrics.json")
lstm_metrics = load_json_if_exists(METRICS_DIR / "lstm_metrics.json")
comp_metrics = load_json_if_exists(METRICS_DIR / "comparison_metrics.json")

if nn_metrics is None or lstm_metrics is None:
    st.warning(
        "Complete evaluation metrics are not available yet. Please run `notebooks/TextPrint_AI_Complete.ipynb` "
        "(or the modular scripts in `src/`) to generate actual experimental results."
    )
    if nn_metrics is not None:
        st.info("Feedforward NN metrics are available; waiting for Sequence LSTM training to finish.")
        st.json(nn_metrics["val_summary"])
    st.stop()

nn_tm = nn_metrics["test_metrics"]
lstm_tm = lstm_metrics["test_metrics"]

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("NN Test Accuracy", f"{nn_tm['accuracy']*100:.2f}%", delta=f"Macro F1: {nn_tm['macro_f1']:.4f}")
c2.metric("LSTM Test Accuracy", f"{lstm_tm['accuracy']*100:.2f}%", delta=f"Macro F1: {lstm_tm['macro_f1']:.4f}")
c3.metric("NN Inference Speed", f"{nn_tm['inference_ms_per_sample']:.3f} ms/text", delta=f"Train: {nn_tm['training_time_sec']:.1f}s")
c4.metric("LSTM Inference Speed", f"{lstm_tm['inference_ms_per_sample']:.3f} ms/text", delta=f"Train: {lstm_tm['training_time_sec']:.1f}s")

summary_rows = [
    {
        "Architecture": "Model 1: Feedforward NN (TF-IDF)",
        "Selected Config": nn_metrics["selected_config"]["name"],
        "Test Accuracy": nn_tm["accuracy"],
        "Macro Precision": nn_tm["macro_precision"],
        "Macro Recall": nn_tm["macro_recall"],
        "Macro F1": nn_tm["macro_f1"],
        "Weighted F1": nn_tm["weighted_f1"],
        "Unseen-Prompt Acc": nn_metrics["verified_unseen_prompt_test_summary"]["accuracy"],
        "Train Time (s)": nn_tm["training_time_sec"],
        "Inference (ms/sample)": nn_tm["inference_ms_per_sample"],
    },
    {
        "Architecture": "Model 2: Sequence LSTM (Embeddings)",
        "Selected Config": lstm_metrics["selected_config"]["name"],
        "Test Accuracy": lstm_tm["accuracy"],
        "Macro Precision": lstm_tm["macro_precision"],
        "Macro Recall": lstm_tm["macro_recall"],
        "Macro F1": lstm_tm["macro_f1"],
        "Weighted F1": lstm_tm["weighted_f1"],
        "Unseen-Prompt Acc": lstm_metrics["verified_unseen_prompt_test_summary"]["accuracy"],
        "Train Time (s)": lstm_tm["training_time_sec"],
        "Inference (ms/sample)": lstm_tm["inference_ms_per_sample"],
    },
]
st.subheader("Head-to-Head Test Set Summary (10,863 Held-Out Passages)")
st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

tab_perf, tab_cm, tab_train, tab_research = st.tabs([
    "📈 Overall & Per-Class Metrics",
    "🧩 Confusion Matrices & Sibling Errors",
    "📉 Training Curves & Hyperparameters",
    "🔬 Generalization, Leakage & Robustness",
])

with tab_perf:
    f_ov = FIGURES_DIR / "comparison_overall_metrics.png"
    f_pc = FIGURES_DIR / "comparison_per_class_f1.png"
    if f_ov.exists():
        st.image(str(f_ov), caption="Overall Test Metrics: Feedforward NN vs Sequence LSTM", width="stretch")
    if f_pc.exists():
        st.image(str(f_pc), caption="Per-Class Test F1-Score Across All 18 LLM Classes", width="stretch")

    st.markdown("#### Per-Class Precision, Recall, F1-Score & Support")
    per_cls_rows = []
    for cname in nn_tm["class_names"]:
        n_c = nn_tm["per_class"][cname]
        l_c = lstm_tm["per_class"][cname]
        per_cls_rows.append({
            "LLM Class": cname,
            "Test Support": n_c["support"],
            "NN Precision": n_c["precision"],
            "NN Recall": n_c["recall"],
            "NN F1": n_c["f1_score"],
            "LSTM Precision": l_c["precision"],
            "LSTM Recall": l_c["recall"],
            "LSTM F1": l_c["f1_score"],
            "F1 Diff (NN - LSTM)": round(n_c["f1_score"] - l_c["f1_score"], 4),
        })
    st.dataframe(pd.DataFrame(per_cls_rows), width="stretch", hide_index=True)

with tab_cm:
    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        nn_cm_fig = FIGURES_DIR / "nn_confusion_matrix.png"
        if nn_cm_fig.exists():
            st.image(str(nn_cm_fig), caption="Feedforward NN Confusion Matrix (Row Recall %)", width="stretch")
        st.markdown("**Top Confused Pairs — Feedforward NN**")
        st.dataframe(pd.DataFrame(nn_tm["top_confused_pairs"][:8]), width="stretch", hide_index=True)

    with cm_col2:
        lstm_cm_fig = FIGURES_DIR / "lstm_confusion_matrix.png"
        if lstm_cm_fig.exists():
            st.image(str(lstm_cm_fig), caption="Sequence LSTM Confusion Matrix (Row Recall %)", width="stretch")
        st.markdown("**Top Confused Pairs — Sequence LSTM**")
        st.dataframe(pd.DataFrame(lstm_tm["top_confused_pairs"][:8]), width="stretch", hide_index=True)

    if comp_metrics is not None:
        st.markdown("#### AI Lab-Level Accuracy & Intra-Lab Sibling Error Breakdown")
        h2h = comp_metrics["nn_vs_lstm_head_to_head"]
        lab_err_df = pd.DataFrame([
            {
                "Model": "Feedforward NN",
                "6-Lab Family Accuracy": h2h["Feedforward_NN"]["lab_level_accuracy"],
                "Total Model Errors": h2h["Feedforward_NN"]["total_model_errors"],
                "Intra-Lab Sibling Errors": h2h["Feedforward_NN"]["intra_lab_sibling_errors"],
                "Intra-Lab Error Share (%)": h2h["Feedforward_NN"]["intra_lab_error_share_pct"],
                "Cross-Lab Errors": h2h["Feedforward_NN"]["cross_lab_errors"],
            },
            {
                "Model": "Sequence LSTM",
                "6-Lab Family Accuracy": h2h["Sequence_LSTM"]["lab_level_accuracy"],
                "Total Model Errors": h2h["Sequence_LSTM"]["total_model_errors"],
                "Intra-Lab Sibling Errors": h2h["Sequence_LSTM"]["intra_lab_sibling_errors"],
                "Intra-Lab Error Share (%)": h2h["Sequence_LSTM"]["intra_lab_error_share_pct"],
                "Cross-Lab Errors": h2h["Sequence_LSTM"]["cross_lab_errors"],
            },
        ])
        st.dataframe(lab_err_df, width="stretch", hide_index=True)

with tab_train:
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        if (FIGURES_DIR / "nn_training_curves.png").exists():
            st.image(str(FIGURES_DIR / "nn_training_curves.png"), width="stretch")
        if (FIGURES_DIR / "nn_hyperparameter_comparison.png").exists():
            st.image(str(FIGURES_DIR / "nn_hyperparameter_comparison.png"), width="stretch")
        st.markdown("**Feedforward NN Experiments**")
        st.dataframe(pd.DataFrame(nn_metrics["experiments"]), width="stretch", hide_index=True)

    with t_col2:
        if (FIGURES_DIR / "lstm_training_curves.png").exists():
            st.image(str(FIGURES_DIR / "lstm_training_curves.png"), width="stretch")
        if (FIGURES_DIR / "lstm_hyperparameter_comparison.png").exists():
            st.image(str(FIGURES_DIR / "lstm_hyperparameter_comparison.png"), width="stretch")
        st.markdown("**Sequence LSTM Experiments**")
        st.dataframe(pd.DataFrame(lstm_metrics["experiments"]), width="stretch", hide_index=True)

with tab_research:
    if comp_metrics is None:
        st.info("Run Part 4 of `notebooks/TextPrint_AI_Complete.ipynb` or `python -m src.evaluation.compare_models` to view research studies.")
    else:
        r1, r2 = st.columns(2)
        with r1:
            if (FIGURES_DIR / "comparison_accuracy_by_length.png").exists():
                st.image(str(FIGURES_DIR / "comparison_accuracy_by_length.png"), width="stretch")
            st.dataframe(pd.DataFrame(comp_metrics["length_bucket_analysis"]), width="stretch", hide_index=True)

        with r2:
            if (FIGURES_DIR / "comparison_robustness_edits.png").exists():
                st.image(str(FIGURES_DIR / "comparison_robustness_edits.png"), width="stretch")
            st.dataframe(pd.DataFrame(comp_metrics["surface_edit_robustness_experiment"]), width="stretch", hide_index=True)

        st.divider()
        r3, r4 = st.columns(2)
        with r3:
            if (FIGURES_DIR / "comparison_prompt_leakage_study.png").exists():
                st.image(str(FIGURES_DIR / "comparison_prompt_leakage_study.png"), width="stretch")
            st.dataframe(pd.DataFrame(comp_metrics["prompt_leakage_experiment"]).T, width="stretch")

        with r4:
            if (FIGURES_DIR / "comparison_imbalance_vs_f1.png").exists():
                st.image(str(FIGURES_DIR / "comparison_imbalance_vs_f1.png"), width="stretch")
            st.markdown("**Overfitting & Generalization Gap at Best Validation Loss Epoch**")
            st.dataframe(pd.DataFrame(comp_metrics["overfitting_analysis"]).T, width="stretch")
