# ML Algorithm Benchmarking & Experiment Platform

[Python](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2F)
[scikit-learn](https://www.google.com/search?q=https%3A%2F%2Fscikit-learn.org%2F)
[XGBoost](https://www.google.com/search?q=https%3A%2F%2Fxgboost.readthedocs.io%2F)
[LightGBM](https://www.google.com/search?q=https%3A%2F%2Flightgbm.readthedocs.io%2F)
[](https://colab.research.google.com/drive/1WC9y_PM7nov52Yh23fYuloHmgCAXIQm5?usp=sharing)

An end-to-end, leakage-safe **Machine Learning Benchmarking & Experimentation Platform** designed to evaluate, compare, explain, and audit classical ML algorithms across four core applied Data Science paradigms: **Tabular Classification**, **Time Series Forecasting**, **Hybrid Recommendation**, and **Unsupervised Segmentation & Consensus Anomaly Detection**.

---

## Why This Project Stands Out

Most portfolio notebooks train a single model with default accuracy and stop. This platform mirrors **production Data Science rigor**:

- **Zero Data Leakage:** All feature scaling, imputation, rare-category grouping, and 99th-percentile outlier capping (`AdultFeatureEngineer`) are fit strictly inside Stratified 5-Fold CV pipelines. Decision thresholds are tuned exclusively on **Out-of-Fold (OOF) validation probabilities** before touching the holdout test set.
- **Accuracy vs. Engineering Latency:** Every model is benchmarked not only on **PR-AUC**, **ROC-AUC**, and **F1**, but also on **training time** and **inference latency (ms per 1,000 rows)** to surface real production Pareto trade-offs.
- **Responsible AI & Explainability:** Includes **Brier Score probability calibration**, **model-agnostic Permutation Importance**, optional **SHAP**, and a **Subgroup Fairness Audit** across `sex` and `age_group` (Selection Rate, TPR/Equal Opportunity Gap, FPR, F1).
- **Real Offline Evaluation Across All Paradigms:** Chronological splits for both Time Series and Recommendation (`Precision@5`, `Recall@5`, `NDCG@5`, Catalog & Cold-Start Coverage), plus multi-seed ARI stability testing and consensus anomaly detection (`>= 2` detectors).

## System Architecture

```mermaid
flowchart LR
    A["Raw Data Ingestion"] --> B["Cleaning & Schema Audit"]
    B --> C["Leakage-Safe CV Pipeline<br/>(AdultFeatureEngineer + ColumnTransformer)"]
    C --> D["Module 1: Tabular Classification<br/>(9 Models + Tuning + OOF Threshold)"]
    D --> E["Explainability & Fairness Audit<br/>(Permutation, Calibration, Subgroup Slices)"]
    B --> F["Module 4: Segmentation & Anomalies<br/>(KMeans/GMM + IsoForest/DBSCAN/AE)"]
    G["Chronological Demand Series"] --> H["Module 2: Time Series Benchmark<br/>(Naive, ARIMA, SARIMA)"]
    I["Implicit Interactions + Metadata"] --> J["Module 3: Hybrid Recommender<br/>(SVD + TF-IDF + Sequence + UCB Bandit)"]
```

## Key Exploratory Findings (Adult Census Income — 48,790 Cleaned Rows)

| Signal | Quantitative Finding | Modeling Decision |
| :--- | :--- | :--- |
| **Class Imbalance** | `76.06%` `<=50K` (37,109) vs. `23.94%` `>50K` (11,681) | Optimize **PR-AUC** (Average Precision) + class weighting + OOF threshold tuning |
| **Capital-Gain Leverage** | `capital-gain > 0` lifts `>50K` rate from `20.53%` to `61.73%` (**3× lift**) | Engineer `has_capital_gain`, `net_capital`, and `log1p` transforms |
| **Informative Missingness** | `workclass = Unknown` has `9.5%` `>50K` rate vs. `24.8%` known (`9.4%` vs. `24.8%` for `occupation`) | Preserve `"Unknown"` as an explicit category + add `unknown_count` feature |
| **Demographic Shifts** | Mean `>50K` vs. `<=50K`: Education `11.60` vs. `9.60` yrs; Hours `45.45` vs. `38.84`/wk; Age `44.28` vs. `36.88` | Retain non-linear age/workload interactions; audit subgroup fairness post-training |

## Benchmark Results

### 1. Tabular Classification (Stratified 5-Fold CV — Adult Census)

> Run **Section 11** of the notebook (`Run All` in Colab) and paste the generated Markdown table below.

| Model | Family | CV PR-AUC (Mean ± Std) | CV ROC-AUC | CV F1 | Fit Time (s) | Infer (ms / 1k) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `[Top Model]` | `tree` | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` |

### 2. Time Series Forecasting (Chronological 12-Month Holdout)

| Model | MAE | RMSE | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **SARIMA(1,1,1)(1,1,0,12)** | **76.29** | **95.29** | **4.99%** |
| Naive | 129.49 | 145.02 | 8.52% |
| Seasonal Naive | 145.93 | 156.11 | 9.65% |
| ARIMA(1,1,1) | 140.94 | 184.86 | 9.95% |
| Moving Average (3m) | 200.09 | 243.50 | 12.28% |

*Key Takeaway:* Capturing annual seasonality via `SARIMA(1,1,1)(1,1,0,12)` cuts RMSE by **34.3%** compared to the Naive baseline (`95.29` vs. `145.02`).

### 3. Hybrid Recommendation Engine (Chronological Holdout @ K=5)

> Run **Section 11** of the notebook and paste the real offline evaluation table below.

| Model | Precision@5 | Recall@5 | NDCG@5 | Catalog Coverage | Cold-Start Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Collaborative (SVD) | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` | `0.00` |
| Content-Based (TF-IDF) | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` | `1.00` |
| Hybrid + Seq + UCB Bandit | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` | `[Run notebook]` | `1.00` |

### 4. Unsupervised Segmentation & Consensus Anomaly Detection

Evaluated on an 8,000-row sample of the Adult Census dataset with empirical `K` selection (Silhouette sweep), multi-seed stability (`Adjusted Rand Index`), segment persona profiling, and multi-detector anomaly consensus (`IsolationForest`, `DBSCAN`, and `MLP Autoencoder`).

## Repository Structure

```text
ml-benchmarking-platform/
├── ML_Algorithm_Benchmarking_Platform.ipynb   # Main reproducible benchmark notebook
├── requirements.txt                           # Clean, minimal Python dependencies
├── README.md                                  # Project documentation & results
└── experiments/                               # Auto-generated on run
    ├── models/                                # Saved best tuned sklearn Pipeline (.joblib)
    └── reports/                               # Exported CSV leaderboards & fairness audit
```

## Quickstart

### Option 1: Run in Google Colab (1-Click)
Upload `ML_Algorithm_Benchmarking_Platform.ipynb` to Google Colab (or open via the Colab badge above) and select **Runtime → Run all**.

### Option 2: Run Locally
```bash
git clone https://github.com/[your-username]/ml-benchmarking-platform.git
cd ml-benchmarking-platform
pip install -r requirements.txt
jupyter notebook ML_Algorithm_Benchmarking_Platform.ipynb
```

## Author

**[Your Name]** — Data Science & Machine Learning Portfolio  
[LinkedIn](https://www.google.com/search?q=https%3A%2F%2Flinkedin.com%2Fin%2F%5Byour-handle%5D) | [GitHub](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2F%5Byour-username%5D)
