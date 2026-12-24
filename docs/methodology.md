# Methodology & Experimental Research Findings — TextPrint AI

**Author Roles:** Member 2 (NN), Member 3 (LSTM), and Member 4 (Evaluation & Research Engineer)

---

## 1. Experimental Protocol & Fairness Guarantees

To guarantee a fair scientific comparison between **Model 1 (TF-IDF + Feedforward Neural Network)** and **Model 2 (Tokenization + Embedding + Sequence LSTM)**:
- **Identical Data Partitions:** Both models use the exact same `StratifiedGroupKFold` partitions (`50,640` Train / `10,845` Validation / `10,863` Test passages; `RANDOM_SEED = 42`) across all **18 LLM classes** (`6` AI labs), with **0 canonical prompts shared** across splits.
- **Zero Feature Leakage:** Both `TfidfVectorizer` (NN) and `Tokenizer` (LSTM) are fit **exclusively on the 50,640 training passages**. Validation and Test texts are transformed using only the training vocabulary and IDF statistics.
- **Identical Label Mapping:** Canonical alphabetical ordering (`CLASS_NAMES`, indices `0..17`) is imported from `src/preprocessing/text_cleaner.py` across training, evaluation, and Streamlit inference.
- **Model Selection Criterion:** Hyperparameter candidates are compared strictly on **Validation Macro F1-score** with `EarlyStopping(monitor='val_loss', restore_best_weights=True)`. The single winning configuration for each family is evaluated once on the held-out Test set.

---

## 2. Model 1 — Feedforward Neural Network (TF-IDF)

### Architecture & Hyperparameter Experiments (`src/models/nn_model.py`)
Raw text is normalized via `clean_text_for_nn` (preserving stopwords and dash tokens `emdash`/`endash`) and transformed with `TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.95)`. Sparse matrices are streamed in mini-batches via `SparseTfidfDataset` (`< 100 MB` RAM).

| Experiment | Vocab | N-Grams | Hidden Layers | Activation | Dropout | Class Weights | Epochs | Train Time | Val Accuracy | Val Macro F1 |
|---|---:|---|---|---|---:|---|---:|---:|---:|---:|
| **Exp 1 (Selected)** | **15,000** | **(1, 1)** | **[128]** | **ReLU** | **0.30** | **Unweighted** | **8** | **29.99s** | **0.4064** | **0.3534** |
| Exp 2 | 25,000 | (1, 2) | [256, 128] | ReLU | 0.40 | Tempered Balanced | 5 | 63.96s | 0.3750 | 0.3180 |
| Exp 3 | 30,000 | (1, 2) | [384, 192] | ELU | 0.45 | Tempered Balanced | 4 | 139.17s | 0.3591 | 0.2859 |

**Finding:** On unseen-prompt validation data, the compact 15,000-unigram `Dense(128, ReLU)` network generalized best (`40.64%` Val Accuracy, `0.3534` Val Macro F1), whereas wider 2-layer bigram networks (`6.4M–11.5M` first-layer weights) memorized training-prompt bigrams faster and triggered early stopping by epochs 4–5.

---

## 3. Model 2 — Sequence LSTM (Tokenization + Embeddings)

### Architecture & Hyperparameter Experiments (`src/models/lstm_model.py`)
Raw text is normalized via `clean_text_for_lstm` (spacing key punctuation `.,!?;:"()[]` into explicit sequence tokens), converted to integer sequences with `Tokenizer(oov_token='<OOV>')`, and **left-padded (`padding='pre'`, `truncating='post'`)** so trailing padding zeros never overwrite the recurrent hidden state at the end of short passages.

| Experiment | Vocab | Max Len | Embed Dim | LSTM Units | Pooling Mode | Dropout | Class Weights | Epochs | Train Time | Val Accuracy | Val Macro F1 |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| Exp 1 (Baseline) | 15,000 | 120 | 64 | 64 | Final Timestep | 0.30 | Unweighted | 4 | 112.03s | 0.2123 | 0.1207 |
| Exp 2 | 20,000 | 150 | 128 | 96 | `GlobalMaxPooling1D` | 0.35 | Tempered Balanced | 4 | 247.08s | 0.2501 | 0.1900 |
| **Exp 3 (Selected)** | **25,000** | **180** | **128** | **128** | **`GlobalMaxPooling1D`** | **0.40** | **Tempered Balanced** | **5** | **361.42s** | **0.2668** | **0.2255** |

**Finding:** Switching from final-state LSTM (`Exp 1: 0.1207` Macro F1) to sequence-wide temporal max-pooling (`Exp 3: 0.2255` Macro F1) nearly doubled Macro F1 by allowing gradients to flow directly to every timestep, capturing stylometric cues in opening and middle clauses as well as closing clauses.

---

## 4. Head-to-Head Held-Out Test Set Results (`10,863` Passages)

*(Note: 18-class uniform random baseline = `5.56%`; official dataset v22 baseline = `23.30%`.)*

| Metric | Feedforward NN (TF-IDF) | Sequence LSTM (Embeddings) |
|---|---:|---:|
| **18-Class Test Accuracy** | **40.01% (`0.4001`)** | **26.17% (`0.2617`)** |
| **6-Lab Family Accuracy** | **76.05% (`0.7605`)** | **71.07% (`0.7107`)** |
| **Macro Precision** | **0.3554** | 0.2331 |
| **Macro Recall** | **0.3618** | 0.2498 |
| **Macro F1-Score** | **0.3468** | 0.2211 |
| **Weighted F1-Score** | **0.3795** | 0.2369 |
| **Verified Unseen-Prompt Accuracy (`7,712` rows)** | **39.19% (`0.3919`)** | 25.69% (`0.2569`) |
| **Training Time (CPU)** | **29.99 s** | 361.42 s |
| **Inference Latency** | **0.1455 ms / passage** | 0.5669 ms / passage |

### Why TF-IDF + FFNN Outperformed Non-Pretrained Sequence LSTM
1. **Corpus-Level IDF Weighting:** Authorship fingerprinting relies heavily on global lexical frequency ratios across a passage. TF-IDF injects exact corpus-wide Inverse Document Frequency weights analytically, whereas the LSTM must learn `25,000 x 128 = 3.2M` dense word embeddings from scratch on 50,640 passages.
2. **Full-Document Coverage:** TF-IDF aggregates words across the entire passage regardless of length, whereas LSTM sequences are bounded at `max_len = 180` tokens.
3. **Model Complementarity:** The two models agree on `30.07%` of test predictions, and **at least one model predicts the exact right LLM on `50.16%` of all test passages**.

---

## 5. Deep-Dive Empirical Research Studies

### 5.1 Overfitting & Generalization Analysis
- **Feedforward NN:** Best validation loss (`1.7640`) occurred at Epoch 5 (`Train Acc = 61.34%`, `Val Acc = 40.64%`, gap = `20.71` percentage points). `EarlyStopping` + `ReduceLROnPlateau` halted training after Epoch 8 and restored Epoch 5 weights before severe memorization degraded test accuracy (`Test Acc = 40.01%`, matching `Val Acc = 40.64%` within `0.63` pp).
- **Sequence LSTM:** Best validation loss (`2.0196`) occurred at Epoch 3 (`Train Acc = 28.88%`, `Val Acc = 26.68%`, gap = `2.20` pp) with `SpatialDropout1D(0.20)` and `Dropout(0.40)`. After Epoch 3, dense word embeddings began overfitting training prompts (`Train Acc` climbed to `40.07%` while `Val Loss` rose to `2.1509`), which `EarlyStopping` prevented.

### 5.2 Error Analysis & Sibling-Model Confusion (Measured Fact)
- **Over 60% of all 18-class errors occur between sibling models from the same AI lab:** **`60.07%`** (`3,915 / 6,517`) for Feedforward NN and **`60.81%`** (`4,877 / 8,020`) for Sequence LSTM.
- Top confused pairs are almost exclusively intra-family variants:
  - OpenAI GPT-5.6 siblings: `gpt-5.6-sol` ↔ `gpt-5.6-luna` ↔ `gpt-5.6-terra` and `gpt-6-astra`.
  - Google Gemini Flash siblings: `gemini-3.6-flash` ↔ `gemini-3.8-flash` and `gemini-3.7-flash` → `gemini-3.8-flash`.
  - Anthropic Claude siblings: `claude-opus-4-8` ↔ `claude-sonnet-5` ↔ `claude-opus-4-6`.
- Conversely, distinctive standalone architectures achieve much higher per-class F1 (e.g., `claude-opus-5` and `gemini-3.1-pro-preview`).

### 5.3 Controlled Prompt-Leakage Experiment (Measured Fact)
Using an identical 20k-feature TF-IDF probe on the `51,407` prompt-verified passages:
- **Prompt-Grouped Split (`0` shared prompts between Train & Test):** Test Accuracy = **`40.00%`**, Macro F1 = **`0.3292`**.
- **Naive Random Split (`4,406` shared prompts between Train & Test):** Test Accuracy = **`37.07%`**, Macro F1 = **`0.3122`**.
- **Scientific Explanation:** Because each canonical prompt in *Name That LLM* was answered by a *multi-LLM panel* (up to 18 models per prompt), sharing prompts randomly across Train and Test causes **cross-label topic interference**: rare prompt-specific topic nouns (*"Hannibal"*, *"Tulip Mania"*) seen with subset A of models in Train pull predictions away from the true model B answering that same prompt in Test. Prompt-grouped splitting eliminates this spurious topic interference.

### 5.4 Passage Length Sensitivity (Measured Fact)
| Passage Length Bucket | Test Samples | NN Accuracy | NN Macro F1 | LSTM Accuracy | LSTM Macro F1 |
|---|---:|---:|---:|---:|---:|
| Short (`15–69` words) | 2,920 | 31.20% | 0.2723 | 21.78% | 0.1851 |
| Medium (`70–119` words) | 3,802 | 39.87% | 0.3417 | 27.01% | 0.2257 |
| Long (`120–169` words) | 2,093 | 43.24% | 0.3667 | 28.95% | 0.2458 |
| Very Long (`170+` words) | 2,048 | **49.51%** | **0.4347** | 28.03% | 0.2341 |

**Measured Finding:** NN accuracy rises by **+18.31 percentage points** from short snippets (`31.20%`) to 170+ word passages (`49.51%`). LSTM peaks on `120–169` words (`28.95%`) and slightly plateaus at `170+` words (`28.03%`) due to sequence truncation beyond `max_len = 180`.

### 5.5 Surface-Edit Perturbation Robustness vs Human-Paraphrasing Hypothesis
- **Measured Controlled Experiment (`1,000` Stratified Test Passages):**
  - *Original Unedited Text:* NN = `42.10%`, LSTM = `26.60%`
  - *Light Surface Edits (replacing em-dashes + swapping 12 common transitional words/synonyms):* NN = `40.90%` (`-1.20` pp), LSTM = `23.00%` (`-3.60` pp)
  - *Moderate Edits (surface edits + 12% random word deletion):* NN = `39.60%` (`-2.50` pp), LSTM = `21.20%` (`-5.40` pp)
- **Hypothesis for Future Work (Not Claimed as Tested):** While simple automated synonym/dash edits reduce NN accuracy only modestly (`-1.2` to `-2.5` pp), we hypothesize that **deep human sentence-level paraphrasing or cross-LLM rewriting** would substantially degrade both models by altering deeper clause distributions and vocabulary frequencies simultaneously.
