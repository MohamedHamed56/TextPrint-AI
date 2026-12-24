"""
TextPrint AI — Streamlit Entrypoint (Page 1: Home)
Author Role: Member 5 (Application & Integration Developer)

Launch command from project root:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.app_helpers import (
    LAB_DISPLAY_NAMES,
    LSTM_MODEL_PATH,
    METRICS_DIR,
    NN_MODEL_PATH,
    load_json_if_exists,
)
from src.preprocessing.text_cleaner import CLASS_NAMES, MODEL_TO_LAB

st.set_page_config(
    page_title="TextPrint AI — AI Model Fingerprinting",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 TextPrint AI — AI Model Fingerprinting")
st.subheader("Deep Learning Authorship Attribution Across 18 Large Language Models")

st.markdown(
    """
Welcome to **TextPrint AI**, a final-year Computer Science & Artificial Intelligence graduation project.
This application investigates **AI Model Fingerprinting** — the task of analyzing stylistic, lexical, and
structural patterns in a passage of text to estimate **which Large Language Model (LLM)** most likely generated it.
"""
)

st.info(
    "**Important Academic Disclaimer:** Predictions produced by TextPrint AI are probabilistic statistical "
    "estimates based on learned stylometric cues, **not definitive forensic proof of authorship**. Short or "
    "heavily edited texts carry higher uncertainty, and sibling models within the same AI lab often share "
    "overlapping writing habits."
)

# Live Project Status Banner
eda_stats = load_json_if_exists(METRICS_DIR / "dataset_eda_stats.json")
nn_ready = NN_MODEL_PATH.exists()
lstm_ready = LSTM_MODEL_PATH.exists()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Target LLM Classes", f"{len(CLASS_NAMES)} Models (6 Labs)")
col2.metric(
    "Modeling Dataset",
    f"{eda_stats['subset_rows']:,} Passages" if eda_stats else "Not Built Yet",
    delta=f"From {eda_stats['raw_rows']:,} raw pool" if eda_stats else None,
)
col3.metric("Feedforward NN (TF-IDF)", "Ready ✅" if nn_ready else "Not Trained ⚠️")
col4.metric("Sequence LSTM", "Ready ✅" if lstm_ready else "Not Trained ⚠️")

st.divider()

# Explanation of AI Model Fingerprinting & Two Deep Learning Architectures
left_col, right_col = st.columns(2)

with left_col:
    st.markdown("### 🧠 What Is AI Model Fingerprinting?")
    st.markdown(
        """
Even when multiple LLMs answer the **exact same prompt**, different model families and post-training pipelines
leave subtle statistical footprints ("fingerprints") in their prose:
- **Lexical Preferences:** Frequency of specific discourse connectors (*moreover*, *however*, *whilst*, *crucial*).
- **Punctuation & Clause Rhythm:** Characteristic rates of em-dashes (`—`), semicolons, colons, and parentheticals.
- **Local Phrase & Word Order:** Preferred collocations and sentence-opening constructions.

To ensure a fair, leakage-free evaluation, our dataset splits group passages by canonical prompt ID so that
**no prompt seen during training ever appears in the validation or test sets**.
"""
    )

with right_col:
    st.markdown("### ⚖️ Two Deep Learning Architectures Compared")
    st.markdown(
        """
1. **Model 1 — Feedforward Neural Network (TF-IDF Features):**
   - Converts cleaned text into a high-dimensional **TF-IDF vector** (`sublinear_tf=True`), emphasizing distinctive words and phrases regardless of global sentence order.
   - Feeds sparse features into **Dense hidden layers** with non-linear activations, L2 regularization, Dropout, and an 18-way Softmax output layer.

2. **Model 2 — Long Short-Term Memory (LSTM Sequence Network):**
   - Preserves **word and punctuation order** by converting text into integer token IDs (`Tokenizer` fit strictly on training data) and pre-padding sequences.
   - Learns dense **word embeddings** jointly with a recurrent **LSTM layer**, Dropout, Dense hidden layer, and 18-way Softmax classifier.
"""
    )

st.divider()

# Available 18 LLM Classes Grouped by AI Lab
st.markdown("### 🤖 Supported LLM Classes (18 Models Across 6 AI Labs)")
lab_rows = []
for lab_key, lab_title in LAB_DISPLAY_NAMES.items():
    models_in_lab = [m for m in CLASS_NAMES if MODEL_TO_LAB[m] == lab_key]
    lab_rows.append({
        "AI Lab": lab_title,
        "Model Count": len(models_in_lab),
        "LLM Class Labels": ", ".join(models_in_lab),
    })

st.dataframe(pd.DataFrame(lab_rows), width="stretch", hide_index=True)

st.markdown(
    """
### 📌 Navigation Guide
Use the **left sidebar** to explore all five sections of TextPrint AI:
- **1 — Text Prediction:** Enter or sample a passage and compare live predictions & probabilities from both NN and LSTM.
- **2 — Model Comparison:** Inspect head-to-head test metrics, confusion matrices, learning curves, and generalization experiments.
- **3 — Dataset Analysis:** Explore class distributions, passage lengths, prompt-leakage auditing, and EDA figures.
- **4 — About:** View project objectives, technology stack, our 5-member team structure, and project limitations.
"""
)
