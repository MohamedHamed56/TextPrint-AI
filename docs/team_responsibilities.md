# Five-Member Team Structure & Responsibilities — TextPrint AI

This project is organized around a five-student final-year Computer Science & Artificial Intelligence graduation team. Each member owns clean, well-defined modules, notebooks, and documentation so every member can explain, modify, and defend their contribution during the university project discussion.

---

## Member 1 — Team Leader & Dataset Engineer

### Core Responsibilities
- Download, verify, and preserve the raw Kaggle dataset (`crtproduction/name-that-llm-open-pool`) inside `dataset/raw/`.
- Audit data anomalies (missing values, 859 source-appended ID collisions, truncated `<15`-word API outputs, and trailing-colon `prompt_group` placeholders).
- Design stylometry-aware text normalization (`clean_text_base`, `clean_text_for_nn`, `clean_text_for_lstm`) and canonical 18-class label encoding (`CLASS_NAMES`).
- Prevent prompt leakage across Train (70%), Validation (15%), and Test (15%) partitions via `StratifiedGroupKFold`.
- Coordinate shared interfaces (`dataset/splits/*.parquet` and `dataset/processed/label_mapping.json`) across all team members.

### Key Files Owned
- `src/preprocessing/text_cleaner.py`
- `src/preprocessing/dataset_builder.py`
- `notebooks/TextPrint_AI_Complete.ipynb` (Part 1 — EDA & Dataset Preparation)
- `docs/dataset_documentation.md`
- `docs/project_overview.md`

### How to Continue / Extend Work
- Adjust `SUBSET_KEEP_FOLDS` in `src/preprocessing/dataset_builder.py` (e.g., from `3/20 = 15%` up to `10/20 = 50%` or full pool if running on a CUDA GPU machine) and re-run `python -m src.preprocessing.dataset_builder`.

---

## Member 2 — Neural Network Developer

### Core Responsibilities
- Implement TF-IDF feature extraction (`TfidfVectorizer` with sublinear TF scaling, fit strictly on training data).
- Implement memory-efficient sparse mini-batch streaming (`SparseTfidfDataset`) to keep RAM usage under 100 MB.
- Design and compare Feedforward Neural Network (MLP) architectures across vocabulary sizes (`15k–30k`), unigram vs bigram ranges, hidden layer widths, `ReLU` vs `ELU` activations, L2 regularization, Dropout, and tempered balanced class weights.
- Save the winning model (`models/nn/nn_model.keras`), vectorizer (`models/nn/tfidf_vectorizer.joblib`), learning curves, and confusion matrix.

### Key Files Owned
- `src/models/nn_model.py`
- `notebooks/TextPrint_AI_Complete.ipynb` (Part 2 — Feedforward Neural Network)
- `models/nn/`

### How to Continue / Extend Work
- Add character n-gram TF-IDF features (`analyzer='char_wb'`, `ngram_range=(3, 5)`) via `FeatureUnion` alongside word TF-IDF in `build_tfidf_vectorizer()` inside `src/models/nn_model.py` to test punctuation/subword sensitivity.

---

## Member 3 — LSTM Developer

### Core Responsibilities
- Implement word-and-punctuation sequence tokenization (`Tokenizer` with `<OOV>` token, fit strictly on training texts) and pre-padding (`padding='pre'`, `truncating='post'`).
- Build and train the `Embedding -> LSTM -> Dropout -> Dense -> Softmax` neural architecture.
- Compare unidirectional final-state LSTM (`return_sequences=False`) against full-sequence temporal-pooled LSTM (`return_sequences=True` + `GlobalMaxPooling1D`) across vocabulary sizes (`15k–25k`), sequence lengths (`120–180`), embedding dimensions (`64–128`), and LSTM units (`64–128`).
- Save the best LSTM model (`models/lstm/lstm_model.keras`), tokenizer (`models/lstm/lstm_tokenizer.joblib`), and configuration (`models/lstm/lstm_config.json`).

### Key Files Owned
- `src/models/lstm_model.py`
- `notebooks/TextPrint_AI_Complete.ipynb` (Part 3 — Sequence LSTM)
- `models/lstm/`

### How to Continue / Extend Work
- Experiment with `Bidirectional(LSTM(...))` or pre-trained GloVe embeddings in `build_lstm_model()` inside `src/models/lstm_model.py` and log a fourth experiment row in Part 3 of `TextPrint_AI_Complete.ipynb`.

---

## Member 4 — Evaluation & Research Engineer

### Core Responsibilities
- Guarantee a fair comparison between NN and LSTM on the identical `10,863`-passage held-out test set using shared metric functions (`Accuracy`, `Macro/Weighted Precision`, `Recall`, `F1-score`, `Confusion Matrix`, `Training Time`, `Inference Time`).
- Analyze overfitting (`Train - Val` accuracy/loss gap at best epoch) and class-imbalance behavior across all 18 classes.
- Quantify **intra-lab sibling confusion** vs **cross-lab errors** and perform qualitative error analysis on misclassified texts.
- Execute empirical generalization studies: verified unseen-prompt evaluation, controlled naive-random vs prompt-grouped split leakage experiment, passage length bucket analysis, and controlled surface-edit robustness testing.

### Key Files Owned
- `src/evaluation/metrics_utils.py`
- `src/evaluation/compare_models.py`
- `notebooks/TextPrint_AI_Complete.ipynb` (Part 4 — Model Comparison & Research)
- `docs/methodology.md`
- `results/figures/` & `results/metrics/`

### How to Continue / Extend Work
- Add soft-voting ensemble evaluation (`0.5 * P_NN + 0.5 * P_LSTM`) in `src/evaluation/compare_models.py` to test whether combining lexical TF-IDF features with sequential LSTM embeddings improves 18-class Macro F1.

---

## Member 5 — Application & Integration Developer

### Core Responsibilities
- Build the 5-page interactive Streamlit web application (`Home`, `Text Prediction`, `Model Comparison`, `Dataset Analysis`, `About`).
- Integrate both saved Keras models and their exact training preprocessing pipelines (`clean_text_for_nn` + `tfidf_vectorizer.joblib` and `clean_text_for_lstm` + `lstm_tokenizer.joblib`).
- Build side-by-side live prediction cards, probability bar charts, held-out test passage loader, agreement badges, empty/short input validation, and graceful missing-model handling.
- Test end-to-end usability and author user documentation.

### Key Files Owned
- `app/app.py`
- `app/pages/1_Text_Prediction.py`
- `app/pages/2_Model_Comparison.py`
- `app/pages/3_Dataset_Analysis.py`
- `app/pages/4_About.py`
- `app/utils/app_helpers.py`
- `docs/user_guide.md`

### How to Continue / Extend Work
- Add batch CSV/TXT upload prediction or side-by-side NN+LSTM ensemble confidence averaging on `app/pages/1_Text_Prediction.py`.
