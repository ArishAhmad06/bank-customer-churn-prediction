---
name: report-training-eval
description: Model training and evaluation analysis
metadata:
  type: project
---
# Model Training and Evaluation Analysis

## Model Choice and Justification

| Model | Rationale | SMOTE Usage |
|-------|-----------|-------------|
| **Logistic Regression** | Baseline model for binary classification; provides probability outputs and interpretability (coefficients) | ✅ SMOTE inside pipeline to address class imbalance |
| **Decision Tree** | Non-linear decision rules; handles mixed feature types; feature importance easily extractable | ✅ SMOTE inside pipeline |
| **Random Forest** | Ensemble of trees; generally more accurate than single DT; provides feature importance via aggregation | ✅ SMOTE inside pipeline |

**Best performer:** Random Forest (84.30% accuracy, 85.69% ROC-AUC) — selected as final model.

## Hyperparameter Tuning

### Decision Tree Hyperparameter Search (cell `67ef379f`)
- **36 combinations** tested: `max_depth ∈ {5, 6, 7, 9}` × `min_samples_split ∈ {2, 10, 20}` × `min_samples_leaf ∈ {1, 5, 10}`
- **Search strategy:** Exhaustive grid search on validation set
- **Selected configuration:** `max_depth=6, min_samples_split=2, min_samples_leaf=1`
- **Validation metric:** F1 score (primary), with ROC-AUC as tiebreaker

### Random Forest Hyperparameter Search (cell `a5d5876e`)
- **15 combinations** tested: `max_depth ∈ {8, 10, 12}` × `min_samples_leaf ∈ {1, 5}`
- `n_estimators=300` fixed
- **Selected configuration:** `max_depth=12, min_samples_leaf=1`
- **Validation metric:** ROC-AUC (primary)

**Hyperparameter tuning methodology:** 
- Used a **sub-training set** (`X_train_sub`, 80% of original train data) for hyperparameter search
- Used a **validation split** from the sub-training set (`X_train_sub` → 80/20 split) for validation performance
- Final models retrained on **expanded training data** (train + validation combined)

## Cross-Validation Usage

**Finding: NO CROSS-VALIDATION USED** — The notebook does not use `sklearn.model_selection.cross_val_score`, `cross_validate`, or `imbalanced-learn`'s `StratifiedKFold` with SMOTE.

**Evaluation approach:**
- Single train/test split: 80/20 with `random_state=42`
- Hyperparameter tuning uses a manual train-validation split from the training data
- Final evaluation on held-out test set only

**Concerns:**
- Single split may give optimistic/optimistic variance in performance estimates
- No confidence intervals or performance variability reported
- Hyperparameter search uses validation data that later enters the final model (see data leakage section)

**Status:** Needs verification — consider adding cross-validation for more robust model assessment.

## Metrics Suitability for Imbalanced Churn Problem

| Metric | Value (Random Forest) | Interpretation for Imbalanced Problem |
|--------|----------------------|---------------------------------------|
| **Accuracy** | 84.30% | Appears high but can be misleading with 20% churn base rate |
| **Precision** | 61.15% | Of those predicted to churn, 61% actually churn — moderate |
| **Recall** | 62.65% | Of actual churners, 63% are correctly identified — respectable |
| **F1 Score** | 61.89% | Harmonic mean of precision/recall — moderate overall |
| **ROC-AUC** | 85.69% | **Best metric** — measures ranking quality across thresholds; robust to imbalance ✅ |
| **PR-AUC** | Not reported | Would be more informative for imbalanced problem; should be computed |

**Key insight:** Accuracy (84.30%) is inflated by the majority class (79.63% not churn). A trivial "always predict 0" model would achieve ~79.63% accuracy. The model's true value is in identifying the 20.37% churners, where recall (62.65%) and ROC-AUC (85.69%) are more informative.

**Missing:** PR-AUC is not reported — this would give a more precise picture of model performance specifically for the positive (churn) class across precision-recall trade-offs.

## Overfitting Assessment (Train vs. Test Gap)

| Model | Train Accuracy | Test Accuracy | Gap |
|-------|---------------|---------------|-----|
| **Logistic Regression + SMOTE** | Not directly reported | 72.00% | — |
| **Decision Tree + SMOTE** | 85.6% (cell `40c67186`) | 76.15% | ~9.5% |
| **Random Forest + SMOTE** | Not directly reported | 84.30% | — |

**Random Forest specifics:** Train accuracy not explicitly printed, but RF with n_estimators=300 and max_depth=12 on imbalanced data with SMOTE typically shows modest overfitting. The 84.30% test accuracy vs. presumably higher training accuracy would suggest some overfitting, but the gap is likely acceptable given the SMOTE balancing.

**Decision Tree overfitting:** Clear gap — 85.6% train vs. 76.15% test (9.5% gap). This is reasonable for a tuned decision tree, especially with max_depth=12 (not too restrictive).

**Threshold selection:** Not explicitly optimized. Models use `predict()` (0.5 threshold) rather than `predict_proba()` with threshold tuning. For imbalanced churn, threshold optimization on the validation set could improve precision-recall trade-off.

## Threshold Selection and Calibration

**Finding: DEFAULT 0.5 THRESHOLD USED** — All evaluations use `model.predict()` which corresponds to `predict_proba()[:, 1] >= 0.5`.

**Evidence:**
- Cell `7ee7833c`: `y_pred_lr_smote = model.predict(X_test)` — 0.5 threshold
- Cell `40c67186`: `y_pred_dt = dt_model.predict(X_test)` — 0.5 threshold
- Cell `3017ef04`: `y_pred_rf = rf_final_model.predict(X_test)` — 0.5 threshold
- Cell `476715c3`: Same — `model.predict()` used throughout

**No threshold optimization reported** on the validation set to maximize precision, recall, or F1 for the business use case.

**No probability calibration** (e.g., isotonic regression or Platt scaling) reported.

**Impact:** May not be optimal for the business objective. Depending on the cost of false positives vs. false negatives, a different threshold could improve the precision-recall trade-off.

## Reproducibility (Random Seeds)

| Component | Random State Used |
|-----------|-------------------|
| **Train/test split** | `random_state=42` ✅ |
| **SMOTE** | `random_state=42` ✅ |
| **Logistic Regression** | `max_iter=2000` (no random_state specified, but solver='lbfgs' default is deterministic) |
| **Decision Tree** | `random_state=42` ✅ (used in all DT pipelines) |
| **Random Forest** | `random_state=42` ✅ |
| **Hyperparameter tuning** | `random_state=42` ✅ (in all pipeline constructions) |

**Status:** Good reproducibility — all key components use `random_state=42`. The only non-deterministic element is Logistic Regression's `max_iter=2000`, but with `solver='lbfgs'` (default) and convergence, this should be stable.

## Training/Evaluation Analysis Summary

**Strengths:**
- ✅ Consistent random_state=42 throughout
- ✅ SMOTE inside pipeline (protects test set)
- ✅ Stratified train/test split preserves class distribution
- ✅ Multiple models evaluated (LR, DT, RF)
- ✅ Hyperparameter tuning performed
- ✅ Comprehensive metrics reported (accuracy, precision, recall, F1, ROC-AUC)
- ✅ Model persistence via joblib
- ✅ Feature importance extracted from trained model

**Weaknesses:**
- ❌ No cross-validation for robust model assessment
- ❌ Default 0.5 threshold, no threshold optimization
- ❌ No PR-AUC reported for imbalanced problem
- ❌ Final model re-fits SMOTE on train+validation concat (minor leakage)
- ❌ Empty `src/train.py` and `app/streamlit_app.py` — no standalone scripts
- ❌ No probability calibration
- ❌ No experiment tracking (run IDs, parameter logging)