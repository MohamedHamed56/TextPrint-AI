"""
Page 5 — About (Objectives, Stack, 5-Member Team Roles, and Limitations)
Author Role: Member 5 & Team Leader
"""

import streamlit as st

st.set_page_config(page_title="About | TextPrint AI", page_icon="🎓", layout="wide")

st.title("🎓 About TextPrint AI")

st.markdown(
    """
### Project Objectives
**TextPrint AI — AI Model Fingerprinting** was developed by a team of five final-year Computer Science & Artificial
Intelligence students to investigate whether Deep Learning classifiers can distinguish **which specific Large
Language Model** generated an English passage among **18 contemporary LLMs** across **6 AI labs**.

Specifically, our project demonstrates:
1. Rigorous real-world **NLP data auditing, cleaning, and prompt-leakage prevention** on a 482,593-passage corpus.
2. End-to-end design, regularization, and hyperparameter tuning of a **TF-IDF + Feedforward Neural Network (FFNN)**.
3. End-to-end design and tuning of a **Tokenization + Embedding + Long Short-Term Memory (LSTM)** sequence network.
4. Fair, critical **scientific evaluation** (sibling-model confusion, unseen-prompt generalization, length sensitivity, and perturbation robustness).
5. Practical deployment of both trained Deep Learning pipelines in an interactive **Streamlit** application.
"""
)

st.divider()

st.subheader("👥 Five-Member Team Structure & Responsibilities")

t1, t2 = st.columns(2)
with t1:
    st.markdown(
        """
#### Member 1 — Team Leader & Dataset Engineer
- Acquired and audited the Kaggle *Name That LLM — Open Pool (v23)* dataset (`482,593` passages, `34` columns).
- Resolved `859` source-appended ID collisions, filtered `141` truncated fragments, and audited `prompt_canon` / `prompt_group`.
- Built the `StratifiedGroupKFold` pipeline ensuring **zero prompt overlap** across Train, Validation, and Test splits.
- Delivered `src/preprocessing/`, Part 1 of `notebooks/TextPrint_AI_Complete.ipynb`, and `docs/dataset_documentation.md`.

#### Member 2 — Neural Network Developer
- Designed the `clean_text_for_nn` + `TfidfVectorizer` pipeline (fit strictly on training data) with memory-efficient sparse batch streaming.
- Experimented across vocabulary sizes (`15k–30k`), unigrams vs bigrams, hidden-layer topologies, activations (`ReLU`, `ELU`), L2 regularization, Dropout, and class weighting.
- Delivered `src/models/nn_model.py`, Part 2 of `notebooks/TextPrint_AI_Complete.ipynb`, and `models/nn/`.

#### Member 3 — LSTM Developer
- Designed `clean_text_for_lstm` (preserving spaced stylometric punctuation tokens), `Tokenizer`, and `padding='pre'` sequence conversion.
- Compared final-state unidirectional LSTM against sequence-pooled LSTM configurations across vocabulary sizes (`15k–25k`), sequence lengths (`120–180`), embedding dimensions (`64–128`), and LSTM units (`64–128`).
- Delivered `src/models/lstm_model.py`, Part 3 of `notebooks/TextPrint_AI_Complete.ipynb`, and `models/lstm/`.
"""
    )

with t2:
    st.markdown(
        """
#### Member 4 — Evaluation & Research Engineer
- Established fair head-to-head evaluation on the identical `10,863`-passage held-out test set (Accuracy, Precision, Recall, Macro/Weighted F1, Confusion Matrices, Training & Inference latency).
- Quantified overfitting gaps, **intra-lab sibling confusion rates**, class-imbalance effects, text-length scaling, controlled prompt-leakage comparison, and surface-edit perturbation robustness.
- Delivered `src/evaluation/`, Part 4 of `notebooks/TextPrint_AI_Complete.ipynb`, and `docs/methodology.md`.

#### Member 5 — Application & Integration Developer
- Built the 5-page Streamlit web application (`app/app.py` and `app/pages/`) integrating both trained Keras models and their exact preprocessing pipelines.
- Implemented side-by-side live prediction, class probability charts, unseen test-sample browser, interactive evaluation dashboards, and graceful fallback checks.
- Delivered `app/` and `docs/user_guide.md`.
"""
    )

st.divider()

col_tech, col_lim = st.columns(2)

with col_tech:
    st.subheader("🛠️ Technologies Used")
    st.markdown(
        """
- **Language & Environment:** Python 3.13 on Windows 11
- **Deep Learning:** TensorFlow 2.22 / Keras 3.16
- **Machine Learning & Metrics:** Scikit-learn (`TfidfVectorizer`, `StratifiedGroupKFold`, evaluation metrics)
- **Data Processing:** Pandas, NumPy, PyArrow (Parquet), Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web Interface:** Streamlit
- **Experimentation:** Unified Jupyter Notebook (`notebooks/TextPrint_AI_Complete.ipynb`)
"""
    )

with col_lim:
    st.subheader("⚠️ Project Limitations & Ethical Notes")
    st.markdown(
        """
- **Estimates, Not Proof:** Model predictions reflect statistical similarity to 18 known LLM classes and must **never** be used as standalone proof of authorship or academic misconduct.
- **Closed-Set Assumption:** Classifier softmax probabilities sum to 100% over the 18 trained LLMs; human-written texts or unseen models (e.g., Llama, Mistral) will still be mapped to the closest of the 18 classes.
- **Sibling-Model Overlap:** Closely related models from the same lab (such as `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, or `gemini-3.6/3.7/3.8-flash`) share substantial stylistic overlap.
- **Sensitivity to Heavy Paraphrasing & Short Texts:** Accuracy increases on longer paragraphs (`120+` words) and degrades on very short snippets (`< 30` words) or heavily human-edited prose.
- **CPU Subset Scope:** To train multiple neural configurations reproducibly on laptop CPU hardware, experiments use a documented 15% prompt-grouped subset (`72,348` passages) of the `482,452`-passage cleaned pool.
"""
    )
