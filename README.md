# Heart-XAI: A Leakage-Safe, Multi-Model Framework for Explainable Heart Disease Prediction with Clinical Threshold Optimization

**Authors:** Dev Gami (23BIT078), Manas Jha (23BIT083)  
**Supervisor:** Dr. Bablu Kumar Singh (Assistant Professor, Department of ICT)  
**Institution:** Department of Information and Communication Technology, School of Technology, Pandit Deendayal Energy University (PDEU), Gandhinagar (AY 2026–2027)

---

## 1. Project Overview

**Heart-XAI** is an end-to-end, leakage-free machine learning framework for binary Coronary Artery Disease (CAD) screening (`num > 0`) on the merged four-site UCI Heart Disease dataset (Cleveland, Hungarian, Swiss, and VA Long Beach cohorts; **920 raw rows → 918 deduplicated records across 11 interoperable clinical predictors**).

To prevent common methodological flaws found in clinical ML literature (pre-split SMOTE/imputation leakage, duplicate patient straddling, arbitrary `0.50` probability cutoffs, and single-method XAI plots), Heart-XAI enforces:
1. **Cluster-Aware Data Splitting:** Exact duplicates removed prior to splitting; near-duplicate clinical profiles clustered via Gower distance (`d < 0.05`, 35 clusters / 104 rows) and isolated using `StratifiedGroupKFold` (`site × target`) into **Train (`N = 734`)** and a **SHA-256 Locked Test Vault (`N = 184`)**.
2. **Fold-Isolated Preprocessing:** Median/mode `SimpleImputer(add_indicator=True)`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` fitted strictly inside each training fold via Scikit-Learn `ColumnTransformer`.
3. **22 Automated Leakage & Integrity Tests:** Adversarial positive controls (including a 1-NN memorizing trap and a `Pipeline.fit` OOF spy assertion) in `tests/test_leakage.py`.
4. **Multi-Model Optimization & OOF Clinical Thresholding:** Seven distinct classifiers (**Logistic Regression**, **Linear SVM (Platt)**, **Random Forest**, **Extra Trees**, **XGBoost**, **Multilayer Perceptron**, and **Stacking Ensemble**) plus a **Stratified Dummy** baseline tuned over 15 shared CV folds (5-fold × 3-repeat `StratifiedGroupKFold`) with 40 Optuna TPE trials and verified via nested CV (15 outer × 3 inner × 25 trials). Per-model thresholds `t*` are frozen solely on out-of-fold probabilities to guarantee **minimum clinical recall ≥ 0.85**.
5. **Cryptographic Protocol Freeze (`FREEZE.json`):** Locks `config_hash`, `fold_hash`, `test_index_hash`, hyperparameters, thresholds, and metric list before any holdout evaluation runs.
6. **Holdout Statistical Evaluation & Auditing:** 2,000-bootstrap 95% confidence intervals, paired difference tests, calibration curves/ECE/Brier/slope, three-tier RF risk stratification, error analysis, dual TreeSHAP/KernelSHAP + LIME (5,000 samples) + Kendall `τ` agreement + 30-seed LIME stability + PDP/ICE plots, OOF Sex/Age fairness audits, and Leave-One-Hospital-Out (LOHO) external validation.

---

## 2. Directory Structure

```text
code/
├── run_experiment.py              # Unified stage CLI orchestrator (data -> split -> audit -> tune -> freeze -> evaluate -> explain)
├── config.yaml                    # Single source of truth for seeds, features, CV, models, metrics & XAI parameters
├── requirements.txt               # Python package dependencies (verified on Python 3.13 + sklearn 1.8 + XGBoost 3.4)
├── pytest.ini                     # Pytest configuration for leakage audit suite
├── README.md                      # This guide
├── ARCHITECTURE.md                # Detailed engineering architecture reference
├── LIMITATIONS.md                 # Documented methodological & clinical limitations
├── decision_log.md                # Timestamped engineering decisions & fixes
│
├── src/
│   ├── data/
│   │   ├── loader.py              # Raw UCI ingestion & 3-guard locked test access (ALLOW_TEST=1, FREEZE.json, test_access.log)
│   │   ├── audit.py               # Binarization, impossible-zero removal (172 chol + 1 trestbps), dedup, Gower clustering
│   │   ├── eda.py                 # Automated pre-split & train-only exploratory visualizations
│   │   ├── split.py               # Group-aware 80/20 split, 5x3 CV fold generation, SHA-256 index hashing
│   │   └── validate.py            # Schema & integrity validation helpers
│   ├── preprocessing/
│   │   └── pipeline.py            # Fold-isolated ColumnTransformer, 7 estimator builders, StackingClassifier & OHE feature map
│   ├── models/
│   │   ├── search_spaces.py       # Optuna hyperparameter search spaces
│   │   └── train.py               # Optuna TPE tuning, nested CV, OOF probability aggregation, recall>=0.85 threshold selection
│   ├── utils/
│   │   └── freeze.py              # Write & verify cryptographic SHA-256 digests in results/FREEZE.json
│   ├── evaluation/
│   │   └── evaluate.py            # Locked test evaluation: 12 metrics, 2,000-bootstrap CIs, paired tests, tiers, ROC/PR/Cal/CM plots
│   └── explainability/
│       ├── xai.py                 # TreeSHAP/KernelSHAP (summed back to 11 features), LIME, Kendall tau, 30-seed stability, PDP/ICE
│       ├── fairness.py            # OOF subgroup fairness audit (Sex & Age cohorts with sample guards n>=30, cls>=10)
│       └── loho.py                # Leave-One-Hospital-Out cross-site generalization validation
│
├── tests/
│   ├── conftest.py                # Pytest path setup
│   └── test_leakage.py            # 22 automated data, split, pipeline, spy-OOF, and governance integrity tests
│
├── scripts/
│   └── smoke_test_tune.py         # Quick 2-trial sanity test across model stack
│
├── data/
│   ├── raw/                       # Original UCI processed data files (processed.cleveland/hungarian/switzerland/va.data)
│   ├── interim/clean.parquet      # Audited 918-row parquet dataset
│   ├── processed/clean.csv        # Audited 918-row CSV dataset
│   └── splits/                    # split_v1.json (734 train / 184 test), folds.json (15 CV folds), test_indices.sha256
│
└── results/                       # Complete verified outputs, fitted frozen models, metrics, tables & 45 figures
    ├── FREEZE.json                # Locked protocol parameters, operating thresholds & SHA-256 verification digests
    ├── model_comparison.csv       # Locked test set metrics + 2,000-bootstrap 95% CIs across all 8 pipelines
    ├── cv/                        # cv_summary.csv + per-model Optuna SQLite DBs, trials, nested CV CSVs, OOF parquets
    ├── models/                    # All 8 frozen pipelines (*_train_fit.joblib) ready for direct inference/evaluation
    ├── predictions/               # test_predictions.csv (locked test probabilities per model)
    ├── metrics/                   # data_audit.md, class_balance.csv, missingness_by_site.csv, paired_differences.csv, tier_table.csv, error_analysis.csv, etc.
    ├── fairness/fairness_summary.csv
    ├── loho/loho_summary.csv
    ├── xai/                       # 35 CSVs: SHAP, LIME, Agreement, 30-seed Stability, and PDP data per model
    ├── figures/                   # 45 generated PNGs: roc_curves.png, pr_curves.png, calibration_curves.png, confusion_matrices_frozen.png, eda_presplit/, eda_train/, xai/
    └── logs/test_access.log       # Timestamped audit trail of every access to the locked test set
```

---

## 3. Environment Setup

- **Recommended Python:** Python 3.11+ (verified cleanly on **Python 3.13.15**, **NumPy 2.3.4**, **Pandas 3.0.2**, **Scikit-Learn 1.8.0**, **XGBoost 3.4.1**, **Optuna 5.0.0**, **SHAP 0.52.0**, **LIME**, **Gower**).

Open a terminal inside the `code/` directory:

```powershell
# 1. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS alternative:
# python3 -m venv .venv && source .venv/bin/activate

# 2. Install all dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Quick Verification Commands (Recommended First Run)

All pre-computed datasets, splits, frozen models, metrics, matrices, and figures are already present under `data/` and `results/`. You can immediately verify pipeline integrity without waiting for full Optuna hyperparameter searches:

### A. Run the 22-Test Leakage & Governance Audit (`~6 seconds`)
```bash
python -m pytest
```
Expected result: `22 passed` (verifying target binarization, impossible-zero removal, duplicate exclusion, split disjointness, cluster isolation, SHA-256 hash stability, train-only pipeline stats, no default SMOTE, 1-NN leaky pipeline detection, OOF spy fold isolation, `FREEZE.json`, and `test_access.log` schema).

### B. Verify Cryptographic Freeze & Load All 8 Frozen Models (`~2 seconds`)
```bash
python -c "from pathlib import Path; from src.utils.freeze import verify_freeze; verify_freeze(Path('.')); print('Freeze hashes OK!')"
```

### C. Run Fast End-to-End Tuning Sanity Check (`~15 seconds`)
Runs 2 Optuna trials over 2 CV folds across `dummy`, `lr`, `rf`, `xgb`, and `stack` (outputs written to `results/smoke/` without modifying locked test artifacts):
```bash
python scripts/smoke_test_tune.py
```

---

## 5. Re-Running Stages via `run_experiment.py`

Heart-XAI separates experimentation into explicit gated stages (`data`, `split`, `audit`, `tune`, `freeze`, `evaluate`, `explain`):

### Option 1: Re-run Locked Evaluation & XAI / Fairness / LOHO Using Existing Frozen Models
> **Note:** Running `--stage evaluate` verifies `results/FREEZE.json` SHA-256 digests, sets `ALLOW_TEST=1` internally during evaluation, regenerates `model_comparison.csv`, `paired_differences.csv`, `tier_table.csv`, `error_analysis.csv`, `test_predictions.csv`, ROC/PR/Calibration/Confusion-Matrix figures, and appends audit records to `results/logs/test_access.log`.

```bash
# Re-evaluate all 8 frozen models on the N=184 locked test set (requires Freeze intact)
python run_experiment.py --stage evaluate

# Re-compute LOHO cross-site validation, Sex/Age fairness, SHAP, LIME, agreement, stability & PDP/ICE
python run_experiment.py --stage explain
```

### Option 2: Reproduce the Entire Pipeline from Raw Data (Full Stage-by-Stage Execution)
> **Warning:** Running `--stage split` or `--stage tune` overwrites CV studies/models unless backed up; full 40-trial TPE + 15×3 Nested CV + 4-site LOHO across 7 models takes several minutes.

```bash
# Stage 1 (Gate G0): Load 4 raw UCI files -> clean -> audit -> pre-split EDA -> save clean.parquet/csv
python run_experiment.py --stage data

# Stage 2: Gower cluster (d<0.05) + StratifiedGroupKFold 80/20 split + 5x3 CV folds + train EDA
python run_experiment.py --stage split

# Stage 3 (Gate G1): Run all 22 automated leakage tests
python run_experiment.py --stage audit

# Stage 4: Optuna 40-trial TPE HPO + Nested CV + OOF thresholding (recall>=0.85) + full train refit
python run_experiment.py --stage tune
# (Or tune specific models only, e.g.: python run_experiment.py --stage tune --models svm mlp et)

# Stage 5 (Gate G2): Lock SHA-256 hashes, hyperparameters & operating thresholds into results/FREEZE.json
python run_experiment.py --stage freeze --approved-freeze

# Stage 6 (Gate G3): One-time locked test set evaluation + 2,000-bootstrap CIs + plots
python run_experiment.py --stage evaluate

# Stage 7: Post-hoc XAI (TreeSHAP/KernelSHAP, LIME, Kendall tau, 30-seed stability, PDP/ICE), Fairness & LOHO
python run_experiment.py --stage explain
```

One-command runner across all stages (stops at human gates G1/G2 unless explicitly approved):
```bash
python run_experiment.py --stage all --approved-g1 --approved-freeze
```

---

## 6. Key Verified Outputs & Benchmark Summary (`N = 184` Locked Test Set)

| Model | OOF AUC (`N=734`) | Frozen Threshold `t*` | Test ROC-AUC `[95% CI]` | Test PR-AUC | Test Accuracy | Test Recall | Test F1 | Test Brier | Test ECE |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **MLP** | 0.887 | 0.48 | **0.884** `[0.830, 0.931]` | 0.888 | **0.804** | 0.843 | **0.827** | **0.136** | **0.024** |
| **Stacking** | 0.892 | 0.44 | 0.878 `[0.825, 0.924]` | 0.890 | 0.799 | **0.863** | 0.826 | 0.141 | 0.058 |
| **LR** | **0.893** | 0.42 | 0.879 `[0.825, 0.924]` | 0.891 | 0.772 | 0.833 | 0.802 | 0.141 | 0.049 |
| **Linear SVM** | 0.892 | 0.46 | 0.878 `[0.824, 0.924]` | **0.893** | 0.772 | 0.833 | 0.802 | 0.140 | 0.034 |
| **Random Forest** | 0.888 | 0.44 | 0.872 `[0.817, 0.920]` | 0.875 | 0.793 | 0.853 | 0.821 | 0.146 | 0.071 |
| **Extra Trees** | 0.885 | 0.41 | 0.873 `[0.818, 0.921]` | 0.873 | 0.772 | 0.833 | 0.802 | 0.148 | 0.073 |
| **XGBoost** | 0.888 | 0.47 | 0.866 `[0.811, 0.914]` | 0.881 | 0.766 | 0.824 | 0.796 | 0.148 | 0.038 |
| **Dummy** | 0.511 | 0.50 | 0.511 `[0.438, 0.583]` | 0.560 | 0.522 | 0.608 | 0.585 | 0.478 | 0.478 |

- **Explainability Concordance (`results/xai/`):** SHAP and LIME consistently rank chest pain type (`cp`), exercise-induced angina (`exang`), and `sex` at the top, with significant Kendall rank concordance across all explained models (`τ = 0.8545`, `p < 0.0001` for MLP; `τ = 0.7455` for ET; `τ = 0.7091` for RF; `τ = 0.6727` for SVM & XGB) and `1.000` 30-seed LIME Top-3 stability on MLP, RF, and ET.
- **Fairness & Domain Shift (`results/fairness/`, `results/loho/`):** OOF discrimination stays near parity across sex (MLP AUC Female `0.885` vs Male `0.871`), while a single global cutoff causes lower female sensitivity (`0.707` vs `0.869`), motivating subgroup-specific thresholding. LOHO generalizes well to Hungary (`LR 0.8871`) and Cleveland (`LR 0.8703`), degrades on VA Long Beach (`RF/ET 0.7716`, `MLP 0.5670`), and flags Switzerland (`only 6 negatives`).

---

## 7. Notes & Troubleshooting

- **Windows Multiprocessing:** All estimators (`rf`, `et`, `xgb`, `stack`) intentionally pin `n_jobs=1` to avoid Windows `joblib`/`loky` thread contention inside Optuna CV folds.
- **Scikit-Learn Serialization Compatibility:** The pre-saved `results/models/*_train_fit.joblib` pipelines have been cleanly built and verified on `scikit-learn 1.8.0` and `xgboost 3.4.1`, matching `results/predictions/test_predictions.csv` to `≤ 3.1e-14`.
- **Non-Interactive Plotting:** All plot modules enforce the matplotlib `Agg` backend so scripts execute cleanly in headless or remote environments.
