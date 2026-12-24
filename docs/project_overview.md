# Project Overview — TextPrint AI (AI Model Fingerprinting)

## 1. Problem Statement
As Large Language Models (LLMs) become ubiquitous across education, journalism, and software documentation, researchers increasingly ask not merely *whether* a passage was machine-generated, but **which specific LLM family or version produced it** — a task known as **AI Model Fingerprinting** (multi-class neural authorship attribution).

Even when answering the exact same user prompt, different LLMs exhibit distinct lexical preferences, transitional phrasing, clause structures, and punctuation rhythms due to differences in pre-training corpora, tokenization, reinforcement learning / post-training alignment, and decoding behavior.

## 2. Project Goal
**TextPrint AI** builds, optimizes, and fairly compares two foundational Deep Learning NLP paradigms on **18 contemporary LLM classes** across **6 AI organizations** (*OpenAI, Anthropic, Google, Z.ai, Moonshot AI, and Alibaba Qwen*) using the Kaggle **Name That LLM — Open Pool (v23)** dataset:

1. **Feedforward Neural Network (FFNN) with TF-IDF Representations:** Tests how well sparse bag-of-words / n-gram frequency statistics capture model-specific vocabulary and phrase fingerprints.
2. **Long Short-Term Memory (LSTM) with Learned Token Embeddings:** Tests how well sequential word-and-punctuation modeling captures local syntax and sentence rhythm.

## 3. Core Engineering Principles
- **Authentic Data & Zero Fabrication:** Built directly on the 482,593-passage Kaggle corpus (`crtproduction/name-that-llm-open-pool`), keeping raw data untouched and documenting every cleaning and subsetting step.
- **Strict Leakage Prevention:** Uses `StratifiedGroupKFold` over canonical prompt IDs so the same prompt never crosses Train, Validation, and Test splits, and fits both `TfidfVectorizer` and `Tokenizer` exclusively on the training partition.
- **Student-Appropriate Clarity:** Written in clean, modular Python without unnecessary microservices, Docker containers, or enterprise boilerplate, enabling all five student team members to understand, explain, and extend every component.
- **Honest Scientific Interpretation:** Distinguishes clearly between measured experimental metrics and broader hypotheses, and emphasizes in the Streamlit UI that predictions are statistical estimates rather than proof of authorship.
