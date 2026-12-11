# PromptGuard ML — LLM Prompt Injection & Jailbreak Firewall

A lightweight, real-time **Classical Machine Learning security gatekeeper** built with **Python**, **Scikit-Learn**, and **Streamlit**. PromptGuard ML inspects user prompts *before* they reach a Large Language Model (LLM), classifying them as `0 (Benign)` or `1 (Malicious Injection / Jailbreak)` on standard CPU hardware with full white-box feature attribution (`X · coef_`).

---

## Key Capabilities

- **Zero-Leakage Hybrid Feature Pipeline (`src/features.py`):** Combines a 5,000-feature sublinear `TfidfVectorizer` (1–2 n-grams) with 5 custom structural prompt telemetry signals (`char_length`, `word_count`, `uppercase_ratio`, `special_char_density`, `instruction_override_hits`) inside a Scikit-Learn `ColumnTransformer`, fitted strictly on the stratified training split.
- **4-Model Benchmark Suite (`src/train.py`):** Compares GridSearchCV-tuned **Logistic Regression** (primary white-box baseline), **Calibrated Linear SVM**, **Complement Naive Bayes** (with `MinMaxScaler`), and **Random Forest** (`n_estimators=200`) with balanced class weighting.
- **White-Box Explainability (`src/explain.py`):** Computes exact per-prompt linear contributions (`X · coef_`) to surface the **Top 5 Red-Flag Features** (pushing toward Attack) and **Top 5 Safe Features** (pushing toward Benign).
- **Interactive Cybersecurity Dashboard (`app.py`):**
  - **Live Prompt Scanner:** 58/42 inspector split with 4 one-click presets, Detected Trigger Tokens strip, Structural Telemetry tiles, Probability-vs-Threshold Bullet Gauge, and live White-Box Weights chart.
  - **Sidebar Controls:** Live model switching across all 4 classifiers and dynamic Decision Threshold slider (`τ ∈ [0.10, 0.90]`) demonstrating Precision vs. Recall trade-offs in real time.
  - **Batch CSV Firewall Audit:** Upload any CSV with a `text` column (or load `data/sample_prompts.csv`), inspect threat summary KPIs, and export a flagged CSV report.
  - **Model Comparison & Math Lab:** Metrics comparison table, multi-model ROC-AUC curve, Logistic Regression confusion matrix, and interactive Sigmoid decision boundary visualization $P(y=1 \mid x) = \sigma(w^T x + b)$.

---

## Benchmark Results

Trained and evaluated on [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) (662 unique prompts: 399 Benign / 263 Injection; stratified `80/20` train/test split with `random_state=42`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Avg CPU Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Primary, C=10.0)** | **0.8947** | **0.8980** | **0.8302** | **0.8627** | **0.9550** | **21.55 ms** |
| Linear SVM (Calibrated) | 0.9023 | 0.9000 | 0.8491 | 0.8738 | 0.9559 | 50.06 ms |
| Complement Naive Bayes | 0.8571 | 0.7833 | 0.8868 | 0.8319 | 0.9233 | 17.09 ms |
| Random Forest (200 trees) | 0.9173 | 0.9375 | 0.8491 | 0.8911 | 0.9680 | 203.71 ms |

*(5-fold Stratified CV ROC-AUC for tuned Logistic Regression: `0.9677`.)*

### Diagnostic Plots

| Multi-Model ROC-AUC Comparison | Logistic Regression Confusion Matrix |
|---|---|
| ![ROC Comparison](assets/roc_comparison.png) | ![Confusion Matrix](assets/confusion_matrix.png) |

---

## Project Structure

```text
prompt-injection-firewall/
├── AGENTS.md                 # Project specification & acceptance criteria
├── README.md                 # Project overview & quickstart
├── requirements.txt          # Pinned Python dependencies
├── .streamlit/
│   └── config.toml           # Crisp Light Enterprise theme config
├── data/
│   └── sample_prompts.csv    # 20 diverse benign & jailbreak prompts for batch audit demo
├── models/
│   ├── best_firewall.joblib  # Serialized ColumnTransformer + tuned LogisticRegression
│   ├── all_models.joblib     # All 4 trained pipelines for live switching
│   └── metrics_report.json   # Held-out test metrics & CPU latency report
├── assets/
│   ├── roc_comparison.png    # 300 DPI multi-model ROC-AUC curve
│   └── confusion_matrix.png  # 300 DPI Logistic Regression confusion matrix
├── src/
│   ├── __init__.py
│   ├── features.py           # Custom structural feature extractor & ColumnTransformer
│   ├── train.py              # Leakage-free training, GridSearchCV tuning & artifact export
│   └── explain.py            # Per-prompt white-box attribution (X * coef_)
├── app.py                    # Interactive Streamlit Firewall Dashboard
└── tests/
    └── test_pipeline.py      # Automated pytest verification suite (7 tests)
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train & Export Models (Optional — Pre-Trained Artifacts Included)
```bash
python src/train.py
```

### 3. Run Verification Tests
```bash
pytest tests/test_pipeline.py -v
```

### 4. Launch the Firewall Dashboard
```bash
streamlit run app.py
```

---

## License
MIT
