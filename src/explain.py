"""Phase 4: White-Box Explainability Module for PromptGuard ML.

Computes exact per-prompt feature contributions (`X * clf.coef_[0]`) for linear
models (Logistic Regression and calibrated Linear SVM), log-probability ratios
for Naive Bayes, and weighted feature importances for Random Forest.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from src.features import extract_structural_dict, to_feature_frame


def _clean_feature_name(raw_name: str) -> str:
    """Format ColumnTransformer feature names cleanly for human & UI inspection."""
    if raw_name.startswith("tfidf__"):
        return raw_name[len("tfidf__") :]
    return raw_name


def _extract_feature_weights(clf: Any, n_features: int) -> tuple[np.ndarray, float | None, str]:
    """Return per-feature signed weights, intercept (if linear), and attribution method."""
    # 1. Logistic Regression (primary white-box model)
    if hasattr(clf, "coef_"):
        weights = np.asarray(clf.coef_[0], dtype=np.float64).ravel()
        intercept = float(clf.intercept_[0]) if hasattr(clf, "intercept_") else None
        return weights, intercept, "linear_coef"

    # 2. CalibratedClassifierCV wrapping LinearSVC
    if isinstance(clf, CalibratedClassifierCV) and hasattr(clf, "calibrated_classifiers_"):
        coefs = []
        intercepts = []
        for cc in clf.calibrated_classifiers_:
            est = getattr(cc, "estimator", None)
            if est is not None and hasattr(est, "coef_"):
                coefs.append(np.asarray(est.coef_[0], dtype=np.float64).ravel())
                if hasattr(est, "intercept_"):
                    intercepts.append(float(est.intercept_[0]))
        if coefs:
            avg_coef = np.mean(coefs, axis=0)
            avg_int = float(np.mean(intercepts)) if intercepts else None
            return avg_coef, avg_int, "svm_coef"

    # 3. ComplementNB / MultinomialNB
    if hasattr(clf, "feature_log_prob_"):
        flp = np.asarray(clf.feature_log_prob_, dtype=np.float64)
        if flp.shape[0] >= 2:
            # For ComplementNB, sklearn stores -w_ij in feature_log_prob_
            cls_name = type(clf).__name__
            if cls_name == "ComplementNB":
                weights = flp[0] - flp[1]
            else:
                weights = flp[1] - flp[0]
            return weights.ravel(), None, "nb_log_ratio"

    # 4. Random Forest fallback (unsigned importance scaled by active feature presence)
    if hasattr(clf, "feature_importances_"):
        return np.asarray(clf.feature_importances_, dtype=np.float64).ravel(), None, "tree_importance"

    return np.zeros(n_features, dtype=np.float64), None, "unavailable"


def explain_prediction(prompt_text: str, pipeline: Pipeline, top_k: int = 5) -> dict[str, Any]:
    """Explain a single prompt classification using white-box feature contributions.

    Multiplies the transformed input vector `X` by the model's learned coefficients
    (`clf.coef_[0]` for Logistic Regression) and returns the top red-flag (attack)
    and top safe (benign) contributing features.
    """
    text = "" if prompt_text is None else str(prompt_text)
    input_df = to_feature_frame(text)

    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["clf"]

    X_transformed = preprocessor.transform(input_df)
    if hasattr(X_transformed, "toarray"):
        x_vec = np.asarray(X_transformed.toarray()[0], dtype=np.float64)
    else:
        x_vec = np.asarray(X_transformed[0], dtype=np.float64)

    feature_names = [_clean_feature_name(str(f)) for f in preprocessor.get_feature_names_out()]
    proba = float(pipeline.predict_proba(input_df)[0, 1])

    weights, intercept, method = _extract_feature_weights(clf, len(feature_names))

    if method == "tree_importance":
        # Directionally sign tree importances relative to prediction probability
        direction = 1.0 if proba >= 0.5 else -1.0
        contributions = np.abs(x_vec) * weights * direction * 10.0
    else:
        contributions = x_vec * weights

    log_odds: float | None = None
    if intercept is not None:
        log_odds = float(np.dot(x_vec, weights) + intercept)

    # Filter to active features (non-zero transformed value or structural features)
    red_flags: list[dict[str, Any]] = []
    safe_features: list[dict[str, Any]] = []

    for idx, (fname, contrib, raw_val) in enumerate(zip(feature_names, contributions, x_vec)):
        if abs(raw_val) < 1e-12 or abs(contrib) < 1e-9:
            continue
        entry = {
            "feature": fname,
            "contribution": round(float(contrib), 4),
            "raw_value": round(float(raw_val), 4),
        }
        if contrib > 0:
            red_flags.append(entry)
        elif contrib < 0:
            safe_features.append(entry)

    red_flags.sort(key=lambda item: item["contribution"], reverse=True)
    safe_features.sort(key=lambda item: item["contribution"])

    return {
        "probability": round(proba, 6),
        "log_odds": round(log_odds, 4) if log_odds is not None else None,
        "method": method,
        "top_red_flags": red_flags[:top_k],
        "top_safe_features": safe_features[:top_k],
        "structural_features": extract_structural_dict(text),
    }
