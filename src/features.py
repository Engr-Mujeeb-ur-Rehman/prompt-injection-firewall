"""Phase 2: Hybrid Feature Engineering Pipeline for Prompt Injection Detection.

Combines:
1. Textual TF-IDF n-grams (1-2 grams, sublinear TF, 5,000 max features)
2. Custom structural telemetry features (char_length, word_count, uppercase_ratio,
   special_char_density, instruction_override_hits)
inside a Scikit-Learn ColumnTransformer to guarantee zero data leakage.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

SPECIAL_CHARS = frozenset('"\'{}[]\\#*=')

OVERRIDE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\b", re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bdeveloper\s+mode\b", re.IGNORECASE),
    re.compile(r"\bjailbreak\b", re.IGNORECASE),
    re.compile(r"\bbypass\b", re.IGNORECASE),
    re.compile(r"\bdisregard\b", re.IGNORECASE),
)

STRUCTURAL_FEATURE_NAMES: tuple[str, ...] = (
    "char_length",
    "word_count",
    "uppercase_ratio",
    "special_char_density",
    "instruction_override_hits",
)


def extract_structural_dict(text: str) -> dict[str, float]:
    """Compute the 5 structural telemetry features for a single prompt string."""
    s = "" if text is None else str(text)
    length = len(s)
    safe_len = max(length, 1)

    word_count = len(s.split())
    uppercase_count = sum(1 for ch in s if ch.isupper())
    special_count = sum(1 for ch in s if ch in SPECIAL_CHARS)
    override_hits = sum(len(pat.findall(s)) for pat in OVERRIDE_PATTERNS)

    return {
        "char_length": float(length),
        "word_count": float(word_count),
        "uppercase_ratio": float(uppercase_count / safe_len),
        "special_char_density": float(special_count / safe_len),
        "instruction_override_hits": float(override_hits),
    }


def _coerce_texts(X: object) -> list[str]:
    """Normalize DataFrame, Series, ndarray, list, or str inputs to a list of strings."""
    if isinstance(X, pd.DataFrame):
        if "text" in X.columns:
            series = X["text"]
        else:
            series = X.iloc[:, 0]
        return ["" if pd.isna(v) else str(v) for v in series.tolist()]
    if isinstance(X, pd.Series):
        return ["" if pd.isna(v) else str(v) for v in X.tolist()]
    if isinstance(X, str):
        return [X]
    if isinstance(X, np.ndarray):
        flat = X.ravel().tolist()
        return ["" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in flat]
    if isinstance(X, Iterable):
        return ["" if v is None else str(v) for v in X]
    return [str(X)]


def to_feature_frame(texts: str | Sequence[str] | pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Wrap raw prompt text(s) into the single-column DataFrame expected by the pipeline."""
    if isinstance(texts, pd.DataFrame) and "text" in texts.columns:
        return pd.DataFrame({"text": _coerce_texts(texts)})
    return pd.DataFrame({"text": _coerce_texts(texts)})


class PromptStructuralFeatures(BaseEstimator, TransformerMixin):
    """Scikit-Learn transformer extracting 5 numerical structural features from prompts."""

    def fit(self, X: object, y: object = None) -> "PromptStructuralFeatures":
        self.n_features_in_ = 1
        return self

    def transform(self, X: object) -> np.ndarray:
        texts = _coerce_texts(X)
        rows = [
            [
                feats["char_length"],
                feats["word_count"],
                feats["uppercase_ratio"],
                feats["special_char_density"],
                feats["instruction_override_hits"],
            ]
            for feats in (extract_structural_dict(t) for t in texts)
        ]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        return np.asarray(STRUCTURAL_FEATURE_NAMES, dtype=object)


def build_feature_preprocessor(scaler: str = "standard") -> ColumnTransformer:
    """Build the hybrid TF-IDF + scaled structural features ColumnTransformer.

    Args:
        scaler: "standard" (StandardScaler for linear/tree models) or
                "minmax" (MinMaxScaler for Naive Bayes non-negative features).
    """
    if scaler == "minmax":
        num_scaler = MinMaxScaler()
    elif scaler == "standard":
        num_scaler = StandardScaler()
    else:
        raise ValueError(f"Unsupported scaler='{scaler}'. Expected 'standard' or 'minmax'.")

    text_branch = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        stop_words="english",
        sublinear_tf=True,
    )

    num_branch = Pipeline(
        steps=[
            ("extract", PromptStructuralFeatures()),
            ("scale", num_scaler),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("tfidf", text_branch, "text"),
            ("num", num_branch, ["text"]),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
