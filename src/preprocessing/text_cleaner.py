"""
Shared text preprocessing and label encoding utilities for TextPrint AI.

Design rationale for AI Model Fingerprinting (Stylometry):
- Unlike topic classification, LLM fingerprinting relies heavily on function words
  (stopwords like 'moreover', 'however', 'whilst') and punctuation habits (em-dashes,
  semicolons, colons, parenthetical clauses). Therefore, we intentionally preserve
  stopwords in both pipelines.
- Keep NN (TF-IDF) and LSTM (sequence tokenization) cleaning separate where their
  downstream representations differ, while sharing foundational normalization.
"""

import re
import unicodedata
from typing import Dict, List

# Canonical sorted list of all 18 LLM classes in Name That LLM - Open Pool (v23).
# Using a single deterministic ordering guarantees identical class indices (0..17)
# across the Feedforward NN, LSTM, evaluation scripts, and Streamlit app.
CLASS_NAMES: List[str] = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]

MODEL_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_MODEL: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

MODEL_TO_LAB: Dict[str, str] = {
    "claude-fable-5": "anthropic",
    "claude-opus-4-6": "anthropic",
    "claude-opus-4-8": "anthropic",
    "claude-opus-5": "anthropic",
    "claude-sonnet-5": "anthropic",
    "gemini-3.1-pro-preview": "google",
    "gemini-3.6-flash": "google",
    "gemini-3.7-flash": "google",
    "gemini-3.8-flash": "google",
    "glm-5.3": "zai",
    "glm-5.3-flash": "zai",
    "gpt-5.5": "openai",
    "gpt-5.6-luna": "openai",
    "gpt-5.6-sol": "openai",
    "gpt-5.6-terra": "openai",
    "gpt-6-astra": "openai",
    "kimi-k3": "moonshot",
    "qwen3.8-max": "qwen",
}

# Precompiled regex patterns for fast processing across hundreds of thousands of passages
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"\s+")
# Stylometric punctuation tokens preserved for sequence modeling in LSTM
_LSTM_PUNCT_SPACE_RE = re.compile(r"([.,!?;:\"\(\)\[\]])")


def clean_text_base(text: str) -> str:
    """
    Foundational text normalization shared by all models.
    Normalizes Unicode quotes/dashes, strips HTML/control chars, and collapses whitespace.
    """
    if text is None:
        return ""
    text = str(text)

    # Remove invisible zero-width and control characters
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _CONTROL_RE.sub(" ", text)

    # Preserve distinct em-dash / en-dash signals as explicit tokens before NFKC normalization
    text = text.replace("—", " emdash ").replace("–", " endash ")

    # Normalize curly quotes to standard ASCII equivalents
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )

    text = unicodedata.normalize("NFKC", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" <url> ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def clean_text_for_nn(text: str) -> str:
    """
    Text cleaning tailored for TF-IDF + Feedforward Neural Network.
    Lowercases text while retaining words, contractions, function words, and dash markers
    for word/subword n-gram extraction.
    """
    cleaned = clean_text_base(text).lower()
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def clean_text_for_lstm(text: str) -> str:
    """
    Text cleaning tailored for Tokenization + Embedding + LSTM.
    Separates key stylometric punctuation marks with spaces so the word-level tokenizer
    treats commas, semicolons, colons, quotes, and em-dashes as explicit sequence tokens.
    """
    cleaned = clean_text_base(text).lower()
    cleaned = _LSTM_PUNCT_SPACE_RE.sub(r" \1 ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()
