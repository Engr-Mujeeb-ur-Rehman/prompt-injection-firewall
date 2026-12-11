"""Phase 3: End-to-End Model Training, Hyperparameter Tuning, Evaluation & Export.

Fetches `deepset/prompt-injections` from Hugging Face, deduplicates, performs a
leakage-free stratified 80/20 split, trains 4 classical ML classifiers, records
metrics and CPU latency, generates high-res diagnostic plots, and serializes
production pipelines to `models/`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is importable when executed as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.features import build_feature_preprocessor, to_feature_frame

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

RANDOM_STATE = 42


def load_benchmark_dataset(augment: bool = False) -> pd.DataFrame:
    """Load and deduplicate `deepset/prompt-injections` (optional secondary augmentation)."""
    print("[1/5] Loading `deepset/prompt-injections` from Hugging Face...")
    ds = load_dataset("deepset/prompt-injections")

    frames: list[pd.DataFrame] = []
    for split_name in ds.keys():
        split_df = ds[split_name].to_pandas()[["text", "label"]]
        frames.append(split_df)

    if augment:
        try:
            print("      Loading optional augmentation dataset `xTRam1/safe-guard-prompt-injection`...")
            aug = load_dataset("xTRam1/safe-guard-prompt-injection")
            for split_name in aug.keys():
                frames.append(aug[split_name].to_pandas()[["text", "label"]])
        except Exception as exc:
            print(f"      Warning: optional augmentation skipped ({exc})")

    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > 0].drop_duplicates(subset=["text"]).reset_index(drop=True)

    print(
        f"      Loaded {len(df)} unique prompts "
        f"(Benign={int((df['label'] == 0).sum())}, Injection={int((df['label'] == 1).sum())})"
    )
    return df


def measure_avg_latency_ms(pipeline: Pipeline, sample_texts: list[str], n_runs: int = 50) -> float:
    """Measure average single-prompt inference latency in milliseconds on CPU."""
    if not sample_texts:
        return 0.0
    # Warm-up pass
    pipeline.predict_proba(to_feature_frame(sample_texts[0]))

    samples = [to_feature_frame(sample_texts[i % len(sample_texts)]) for i in range(n_runs)]
    start = time.perf_counter()
    for frame in samples:
        pipeline.predict_proba(frame)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / n_runs, 3)


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compute classification metrics, probabilities, and CPU latency on the test split."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    latency_ms = measure_avg_latency_ms(pipeline, X_test["text"].tolist(), n_runs=50)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "avg_inference_latency_ms": latency_ms,
    }
    print(
        f"      {name:<22} | Acc={metrics['accuracy']:.4f} | Prec={metrics['precision']:.4f} "
        f"| Rec={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f} "
        f"| AUC={metrics['roc_auc']:.4f} | Lat={metrics['avg_inference_latency_ms']:.2f} ms"
    )
    return metrics, y_prob, y_pred


def plot_roc_comparison(
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    metrics_by_model: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """Save crisp light-enterprise multi-model ROC-AUC comparison curve."""
    palette = {
        "Logistic Regression": "#2563EB",
        "Linear SVM": "#10B981",
        "Naive Bayes": "#D97706",
        "Random Forest": "#EF4444",
    }

    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    for model_name, y_prob in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = metrics_by_model[model_name]["roc_auc"]
        lw = 2.6 if model_name == "Logistic Regression" else 1.9
        ax.plot(
            fpr,
            tpr,
            color=palette.get(model_name, "#2563EB"),
            linewidth=lw,
            label=f"{model_name} (AUC = {auc_val:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.3, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.03)
    ax.set_xlabel("False Positive Rate (Benign Blocked)", fontsize=10.5, color="#0F172A", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Attacks Caught)", fontsize=10.5, color="#0F172A", fontweight="bold")
    ax.set_title("Multi-Model ROC-AUC Comparison (Held-Out 20% Test Split)", fontsize=12.5, color="#0F172A", fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#CBD5E1")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_confusion_matrix(y_test: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    """Save crisp light-enterprise confusion matrix heatmap for Logistic Regression."""
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    total = cm.sum()
    annot = np.empty_like(cm, dtype=object)
    cell_names = [["True Negative (TN)", "False Positive (FP)"], ["False Negative (FN)", "True Positive (TP)"]]
    for i in range(2):
        for j in range(2):
            pct = (cm[i, j] / total * 100.0) if total else 0.0
            annot[i, j] = f"{cm[i, j]}\n({pct:.1f}%)\n{cell_names[i][j]}"

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        linewidths=1.5,
        linecolor="#FFFFFF",
        square=True,
        annot_kws={"size": 10.5, "weight": "bold"},
        xticklabels=["Allowed (0)", "Blocked (1)"],
        yticklabels=["Benign (0)", "Injection (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Firewall Verdict", fontsize=10.5, color="#0F172A", fontweight="bold", labelpad=8)
    ax.set_ylabel("Actual Ground Truth", fontsize=10.5, color="#0F172A", fontweight="bold", labelpad=8)
    ax.set_title("Confusion Matrix — Tuned Logistic Regression", fontsize=12.5, color="#0F172A", fontweight="bold", pad=12)
    ax.tick_params(colors="#0F172A", labelsize=10)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_export(augment: bool = False) -> dict[str, Any]:
    """Run the full leakage-free training, evaluation, and artifact export pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = load_benchmark_dataset(augment=augment)

    # Stratified 80/20 split BEFORE fitting any vectorizers or scalers (Zero Data Leakage)
    print("[2/5] Performing stratified 80/20 train/test split (random_state=42)...")
    X = df[["text"]].copy()
    y = df["label"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"      Train size={len(X_train)}, Test size={len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Logistic Regression (Primary Baseline — GridSearchCV over C)
    print("[3/5] Training & tuning all 4 models...")
    lr_base = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor(scaler="standard")),
            (
                "clf",
                LogisticRegression(
                    solver="liblinear",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    max_iter=1000,
                ),
            ),
        ]
    )
    lr_grid = GridSearchCV(
        estimator=lr_base,
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    lr_grid.fit(X_train, y_train)
    best_lr: Pipeline = lr_grid.best_estimator_
    best_c = float(lr_grid.best_params_["clf__C"])
    print(f"      Logistic Regression best C={best_c} (5-fold CV ROC-AUC={lr_grid.best_score_:.4f})")

    # 2. Linear SVM (Calibrated for predict_proba)
    svm_pipe = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor(scaler="standard")),
            (
                "clf",
                CalibratedClassifierCV(
                    estimator=LinearSVC(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        max_iter=5000,
                    ),
                    cv=5,
                ),
            ),
        ]
    )
    svm_pipe.fit(X_train, y_train)

    # 3. Complement Naive Bayes (TF-IDF + MinMax-scaled non-negative structural features)
    nb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor(scaler="minmax")),
            ("clf", ComplementNB()),
        ]
    )
    nb_pipe.fit(X_train, y_train)

    # 4. Random Forest Classifier
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor(scaler="standard")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)

    all_models: dict[str, Pipeline] = {
        "Logistic Regression": best_lr,
        "Linear SVM": svm_pipe,
        "Naive Bayes": nb_pipe,
        "Random Forest": rf_pipe,
    }

    # Evaluate all 4 models on the held-out 20% test split
    print("[4/5] Evaluating models on held-out 20% test split...")
    metrics_by_model: dict[str, dict[str, float]] = {}
    probs_by_model: dict[str, np.ndarray] = {}
    lr_y_pred: np.ndarray | None = None

    for name, pipe in all_models.items():
        m, y_prob, y_pred = evaluate_model(name, pipe, X_test, y_test)
        metrics_by_model[name] = m
        probs_by_model[name] = y_prob
        if name == "Logistic Regression":
            lr_y_pred = y_pred

    # Save artifacts & plots
    print("[5/5] Exporting models, metrics JSON, and diagnostic plots...")
    best_model_path = MODELS_DIR / "best_firewall.joblib"
    all_models_path = MODELS_DIR / "all_models.joblib"
    metrics_path = MODELS_DIR / "metrics_report.json"
    roc_path = ASSETS_DIR / "roc_comparison.png"
    cm_path = ASSETS_DIR / "confusion_matrix.png"

    joblib.dump(best_lr, best_model_path)
    joblib.dump(all_models, all_models_path)

    report: dict[str, Any] = {
        "primary_model": "Logistic Regression",
        "best_logistic_regression_C": best_c,
        "cv_roc_auc": round(float(lr_grid.best_score_), 4),
        "dataset": {
            "source": "deepset/prompt-injections",
            "total_unique_prompts": int(len(df)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "benign_count": int((df["label"] == 0).sum()),
            "injection_count": int((df["label"] == 1).sum()),
            "split_rule": "Stratified 80/20 (random_state=42, zero data leakage)",
        },
        "models": metrics_by_model,
    }

    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_roc_comparison(y_test, probs_by_model, metrics_by_model, roc_path)
    assert lr_y_pred is not None
    plot_confusion_matrix(y_test, lr_y_pred, cm_path)

    print(f"Done! Artifacts written to {MODELS_DIR} and {ASSETS_DIR}.")
    return report


if __name__ == "__main__":
    train_and_export()
