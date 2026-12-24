# User Guide — Running TextPrint AI on Windows 11

**Author Role:** Member 5 (Application & Integration Developer)

---

## 1. Prerequisites & Python Environment

TextPrint AI is tested on **Windows 11** using **Python 3.13** (recommended because TensorFlow 2.22 provides official prebuilt Windows wheels for Python 3.13).

Open **PowerShell** inside the project folder `Desktop\TextPrint-AI`:

```powershell
cd "$env:USERPROFILE\Desktop\TextPrint-AI"
```

### Activate the Existing Virtual Environment
The project already includes a ready-to-use virtual environment at `.venv\`:

```powershell
.\.venv\Scripts\Activate.ps1
```

*(If creating a fresh virtual environment on a teammate's Windows 11 PC, run:)*
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Launching the Streamlit Web Application

From the `TextPrint-AI` root directory (with `.venv` activated), run:

```powershell
streamlit run app/app.py
```

*(Or without activating `.venv` first:)*
```powershell
.\.venv\Scripts\streamlit.exe run app/app.py
```

Streamlit will open automatically in your browser at `http://localhost:8501`.

### Application Pages Overview
1. **Home (`app.py`):** Overview of AI model fingerprinting, readiness indicators for dataset and trained models, and the 18 supported LLM classes grouped across 6 AI labs.
2. **1 — Text Prediction:**
   - Paste any English passage into the input box **or** expand *"Optional: Load an Unseen Passage from the Held-Out Test Split"* to test real ground-truth LLM texts.
   - Click **"Fingerprint Text with Both Models"** to inspect side-by-side NN and LSTM predictions, confidence scores, lab-family probability shares, Top-K probability charts, and model agreement analysis.
   - Empty inputs are rejected cleanly, and short passages (`< 25` words) trigger a stylometric uncertainty warning.
3. **2 — Model Comparison:** Interactive tabs displaying head-to-head test metrics, 18x18 confusion matrices, sibling-error statistics, learning curves, hyperparameter experiments, prompt-leakage study, length sensitivity, and perturbation robustness.
4. **3 — Dataset Analysis:** Summary metrics, split class counts, word/character length percentiles, EDA charts, and a sample passage viewer across all 18 LLMs.
5. **4 — About:** Project goals, technology stack, 5-member responsibilities, and ethical/technical limitations.

---

## 3. Re-Running the Data, Training, and Evaluation Pipelines

If you want to rebuild the splits, re-train the models, or re-generate evaluation figures from scratch, run the modular scripts in order from `Desktop\TextPrint-AI`:

```powershell
$env:PYTHONPATH = "."

# Phase 1: Clean raw Kaggle dataset, build prompt-grouped splits, export EDA plots
python -m src.preprocessing.dataset_builder

# Phase 2: Train & tune TF-IDF Feedforward Neural Network
python -m src.models.nn_model

# Phase 3: Train & tune Sequence LSTM
python -m src.models.lstm_model

# Phase 4: Run head-to-head evaluation, leakage & robustness experiments
python -m src.evaluation.compare_models
```

---

## 4. Working with the Unified Jupyter Notebook

To open and inspect or run the complete experimental notebook interactively:

```powershell
jupyter notebook notebooks/TextPrint_AI_Complete.ipynb
```

The unified notebook (`notebooks/TextPrint_AI_Complete.ipynb`) is structured into four sequential sections:
- **Part 1 — EDA & Dataset Preparation** (Member 1)
- **Part 2 — Feedforward Neural Network (TF-IDF)** (Member 2)
- **Part 3 — Sequence LSTM (Tokenization + Embeddings)** (Member 3)
- **Part 4 — Model Comparison, Error Analysis & Generalization Research** (Member 4)

---

## 5. Troubleshooting

- **"Models not found" message in Streamlit:** Ensure `models/nn/nn_model.keras`, `models/nn/tfidf_vectorizer.joblib`, `models/lstm/lstm_model.keras`, and `models/lstm/lstm_tokenizer.joblib` exist, or run Phases 2 and 3 above.
- **PowerShell execution policy blocks `Activate.ps1`:** Run `.\.venv\Scripts\python.exe -m streamlit run app/app.py` directly without needing `Activate.ps1`.
- **Dataset missing on a teammate's machine:** Download `crtproduction/name-that-llm-open-pool` from Kaggle and extract `ntl_open_pool.parquet` and `prompts.parquet` into `dataset/raw/`, then run `python -m src.preprocessing.dataset_builder`.
