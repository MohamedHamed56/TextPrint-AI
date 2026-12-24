# 🔍 TextPrint AI — AI Model Fingerprinting

**Complete Deep Learning Graduation / Course Project (CS & AI Five-Member Student Team)**

TextPrint AI is an end-to-end Deep Learning text classification and authorship-attribution project that predicts **which Large Language Model (LLM)** most likely generated a given English passage across **18 contemporary LLM classes** from **6 AI labs** (*OpenAI, Anthropic, Google, Z.ai, Moonshot AI, and Alibaba Qwen*).

The project implements, optimizes, and fairly compares two core Deep Learning NLP architectures on identical, prompt-leakage-free dataset splits and deploys both models inside an interactive **5-page Streamlit web application**:
1. **Feedforward Neural Network (FFNN)** trained on sublinear **TF-IDF** representations.
2. **Long Short-Term Memory (LSTM)** sequence network trained on **Tokenization, Pre-Padding, and Learned Word Embeddings**.

---

## 📊 Key Experimental Results (Held-Out Test Set: 10,863 Passages)

Built on the Kaggle **Name That LLM — Open Pool (v23)** dataset (`482,593` raw passages; `72,348` reproducible 15% prompt-grouped modeling subset split `70% / 15% / 15%` with **0 shared prompts** across splits; 18-class random baseline = `5.56%`):

| Metric | Feedforward NN (TF-IDF) | Sequence LSTM (Embeddings) |
|---|---:|---:|
| **18-Class Test Accuracy** | **40.01%** | **26.17%** |
| **6-Lab Family Accuracy** | **76.05%** | **71.07%** |
| **Macro F1-Score** | **0.3468** | **0.2211** |
| **Weighted F1-Score** | **0.3795** | **0.2369** |
| **Verified Unseen-Prompt Accuracy (`7,712` rows)** | **39.19%** | **25.69%** |
| **Intra-Lab Sibling Share of Errors** | **60.07%** | **60.81%** |
| **CPU Training Time** | **29.99 s** | **361.42 s** |
| **Inference Speed** | **0.1455 ms / passage** | **0.5669 ms / passage** |

- **Long-Passage Scaling:** On passages of `170+` words, Feedforward NN accuracy reaches **49.51%** (`0.4347` Macro F1).
- **Sibling-Model Insight:** Both models identify the parent AI lab over **71–76%** of the time; over **60%** of 18-class errors occur between closely related sibling releases (e.g., `gpt-5.6-luna/sol/terra`, `gemini-3.6/3.7/3.8-flash`, `claude-opus-4-6/4-8/sonnet-5`).

---

## 📁 Project Folder Structure

```text
TextPrint-AI/
├── dataset/
│   ├── raw/                        # Untouched Kaggle dataset (ntl_open_pool.parquet, prompts.parquet, CSVs)
│   ├── processed/                  # Cleaned modeling subset & canonical 18-class label_mapping.json
│   └── splits/                     # Leakage-free train.parquet (70%), val.parquet (15%), test.parquet (15%)
├── notebooks/
│   └── TextPrint_AI_Complete.ipynb # Unified executed notebook (Parts 1–4: EDA, FFNN, LSTM & Comparison)
├── src/
│   ├── preprocessing/              # text_cleaner.py (separate NN/LSTM cleaning) & dataset_builder.py
│   ├── models/                     # nn_model.py (FFNN + SparseTfidfDataset) & lstm_model.py (Sequence LSTM)
│   └── evaluation/                 # metrics_utils.py & compare_models.py
├── models/
│   ├── nn/                         # nn_model.keras, tfidf_vectorizer.joblib, nn_config.json
│   └── lstm/                       # lstm_model.keras, lstm_tokenizer.joblib, lstm_config.json
├── app/
│   ├── app.py                      # Page 1: Home (Launch entrypoint)
│   ├── pages/
│   │   ├── 1_Text_Prediction.py    # Page 2: Live NN & LSTM inference, probabilities & agreement
│   │   ├── 2_Model_Comparison.py   # Page 3: Experimental comparison, confusion matrices & curves
│   │   ├── 3_Dataset_Analysis.py   # Page 4: Dataset size, class/length distributions & sample viewer
│   │   └── 4_About.py              # Page 5: Objectives, stack, 5-member team & limitations
│   └── utils/                      # app_helpers.py (cached model loading & unified inference)
├── results/
│   ├── figures/                    # All generated EDA, training curve, confusion matrix & research PNGs
│   └── metrics/                    # JSON metrics & compressed test predictions
├── docs/
│   ├── project_overview.md
│   ├── dataset_documentation.md
│   ├── methodology.md
│   ├── team_responsibilities.md
│   └── user_guide.md
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Quick Start (Windows 11)

### Option 1: One-Click Batch File
Double-click **`run_app.bat`** inside `Desktop\TextPrint-AI\` to launch the Streamlit web application directly in your browser.

### Option 2: From PowerShell
Open PowerShell in `Desktop\TextPrint-AI`:

```powershell
cd "$env:USERPROFILE\Desktop\TextPrint-AI"
.\.venv\Scripts\Activate.ps1
streamlit run app/app.py
```

*(If PowerShell script execution policy restricts `Activate.ps1`, run directly via:)*
```powershell
.\.venv\Scripts\streamlit.exe run app/app.py
```

### Re-Running Any Pipeline Step
```powershell
$env:PYTHONPATH = "."
python -m src.preprocessing.dataset_builder   # Phase 1: Dataset cleaning & prompt-grouped splits
python -m src.models.nn_model                 # Phase 2: TF-IDF Feedforward NN experiments
python -m src.models.lstm_model               # Phase 3: Sequence LSTM experiments
python -m src.evaluation.compare_models       # Phase 4: Head-to-head comparison & research studies
```

---

## 👥 Five-Member Team Division

1. **Member 1 — Team Leader & Dataset Engineer:** Raw Kaggle data audit, cleaning, prompt-grouped splitting, Part 1 of `TextPrint_AI_Complete.ipynb`, `docs/dataset_documentation.md`.
2. **Member 2 — Neural Network Developer:** TF-IDF vectorization, FFNN hyperparameter tuning, Part 2 of `TextPrint_AI_Complete.ipynb`, `models/nn/`.
3. **Member 3 — LSTM Developer:** Stylometric punctuation tokenization, sequence pre-padding, Embedding + LSTM tuning, Part 3 of `TextPrint_AI_Complete.ipynb`, `models/lstm/`.
4. **Member 4 — Evaluation & Research Engineer:** Fair NN vs LSTM benchmarking, sibling-error & overfitting analysis, prompt-leakage & edit-robustness experiments, Part 4 of `TextPrint_AI_Complete.ipynb`, `docs/methodology.md`.
5. **Member 5 — Application & Integration Developer:** 5-page Streamlit web application (`app/`), dual-model inference integration, `docs/user_guide.md`.

---

## ⚠️ Disclaimer
Predictions displayed by TextPrint AI are statistical estimates across 18 trained LLM classes and **do not constitute definitive proof of authorship**.
