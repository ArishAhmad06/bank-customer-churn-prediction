---
name: report-data-leakage
description: Data leakage audit findings
metadata:
  type: project
---
# Data Leakage Audit

## Audit Summary
**Overall Status: NEEDS VERIFICATION** — Several items require careful verification against the actual notebook execution flow.

---

## 1. SMOTE Applied Before Train/Test Split? 

### Notebook Pipeline Path (cells `ae9fce88` → `6cec901f`)
**Finding: LEAKAGE FOUND** — SMOTE is applied INSIDE the training pipeline but the pipeline is fit on `X_train, y_train` only. However, critical concern:

- **Cell `ae9fce88`**: `model.fit(X_train, y_train)` — SMOTE pipeline fitted only on training data ✅
- **Cell `6cec901f`**: `final_model.fit(X_train_final, y_train_final)` — SMOTE re-fitted on expanded training subset that includes validation data ⚠️

**Detailed analysis:**
- The initial model training (cell `dc7d5bea` / `0b4f51f6`) fits the pipeline with SMOTE on `X_train, y_train` only — correct.
- The hyperparameter tuning (cell `cfccfd3b` / `67ef379f`) uses `X_train_sub, y_train_sub` for training and `X_val, y_val` for validation — correct, SMOTE only on training subset.
- **BUT** cell `6cec901f` expands the training set: `X_train_final = pd.concat([X_train_sub, X_val])` and `final_model.fit(X_train_final, y_train_final)` — this re-applies SMOTE on training data that NOW includes the validation set portion.

**Impact:** The final model's training data indirectly contains information from the validation set through the SMOTE oversampling. This is a **minor leakage** — the validation examples are "synthesized" via SMOTE rather than appearing raw, but the boundary between train/val is blurred.

**Status:** Needs verification — confirm whether the final model evaluation uses this expanded-trained model or a separately saved model.

---

## 2. SMOTE Inside Cross-Validation Fold or Whole-Dataset Resampling?

### Notebook Pipeline Path
**Finding: LEAKAGE NOT FOUND (for CV context)** — The notebook does not appear to use sklearn cross-validation (`cross_val_score` / `cross_validate`). All evaluations use a held-out test set (20%).

**SMOTE placement:**
- Within `imblearn.pipeline.Pipeline` → SMOTE is inside the pipeline ✅
- When `model.fit(X_train, y_train)` is called, SMOTE only oversamples the training fold ✅
- No `GridSearchCV` with SMOTE inside CV folds observed in the notebook

**However:** The hyperparameter tuning loop (cell `67ef379f`) manually iterates over hyperparameters, fitting each model on `X_train_sub, y_train_sub` with SMOTE, then evaluating on `X_val, y_val`. This is **not proper nested CV** but is acceptable since it uses a separate validation set, not the test set.

**Status:** Not found (for the test-set evaluation path). The manual hyperparameter loop uses a train-validation split, not CV on the full dataset.

---

## 3. Scalers/Encoders/Imputers Fitted on Full Dataset Before Splitting?

### Notebook Pipeline Path
**Finding: LEAKAGE NOT FOUND** — The preprocessing pipeline is correctly constructed and fitted only on training data.

**Evidence:**
- `preprocessor` (ColumnTransformer) is defined but **not** fit before the train/test split ✅
- `model.fit(X_train, y_train)` fits the entire pipeline (imputer + scaler + SMOTE + classifier) only on training data ✅
- The test set `X_test, y_test` is never used in fitting ✅

**Cell-by-cell verification:**
- Cell `6ac08c84`: Defines `numeric_features` and `categorical_features` lists ✅
- Cell `b281e994`: Defines `numeric_pipeline` with `SimpleImputer(strategy="median")` and `StandardScaler()` — unfitted ✅
- Cell `e9dcb467`: Defines `categorical_pipeline` with `SimpleImputer(strategy="most_frequent")` and `OneHotEncoder(drop="first", handle_unknown="ignore")` — unfitted ✅
- Cell `d5ea6bec`: Defines `preprocessor` as `ColumnTransformer` — unfitted ✅
- Cell `0b4f51f6`: `model.fit(X_train, y_train)` — fits preprocessor SMOTE and classifier on training data only ✅
- Cell `434b83eb`: Markdown section titled "Preprocessing : numeric scaling" — no code that fits before splitting ✅

**Status:** Not found. Scalers and encoders are fitted within the pipeline on training data only.

---

## 4. Evaluation Uses Test Set That Was Resampled or Touched by SMOTE?

### Finding: YES — SMOTE affects the training process but NOT the test set evaluation

**How the test set is protected:**
1. Data is split: 80% train (8,000 rows), 20% test (2,000 rows) — cell `422d3cc3`
2. Model training: `model.fit(X_train, y_train)` — SMOTE oversamples ONLY the 8,000 training rows ✅
3. Prediction: `model.predict(X_test)` — makes predictions on the untouched 2,000 test rows ✅
4. Metrics computed on test set predictions vs. true test labels ✅

**The SMOTE-induced imbalance:** The training set has 20% churn rate originally; after SMOTE it becomes approximately 50/50 (balanced). But the test set retains its original 79.63% / 20.37% distribution.

**Critical question:** Does the evaluation metric (ROC-AUC) appropriately handle the imbalance? ✅ ROC-AUC ranks predictions regardless of threshold, so it's appropriate even with SMOTE-balanced training.

**Status:** Not found — the test set is properly isolated from SMOTE.

---

## 5. Features Derived from Target, or Identifier Columns Left In?

### Finding: NO LEAKAGE

**Target-derived features:** None of the 11 features (CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Geography_Germany, Geography_Spain, Gender_Male) are derived from or correlated with the Exited target in a way that would cause leakage.

**Identifier columns:** RowNumber, CustomerId, Surname are all dropped before modeling ✅ (cell `38d11d61` and notebook consistency check).

**Status:** Not found.

---

## 6. Duplicate Rows Across Train and Test?

### Finding: NO DUPLICATES

**Evidence:**
- Cell `df4f4f0c`: `churn_data.duplicated().sum()` returns 0 ✅
- The train/test split uses `train_test_split` with `stratify=y` and `random_state=42` — each row appears exactly once in either train or test, never both ✅

**Status:** Not found.

---

## Data Leakage Audit Summary Table

| Leakage Item | Status | Evidence |
|-------------|--------|----------|
| SMOTE before train/test split | **Needs verification** | SMOTE inside pipeline fit on train only, but final model re-fits on train+val concat |
| SMOTE inside CV folds | Not found | No CV used; manual train-val split instead |
| Scalers/encoders on full dataset | Not found | Pipeline fits only on X_train |
| Evaluation set touched by SMOTE | Not found | Test set untouched; original distribution preserved |
| Target-derived features | Not found | No features created from target |
| Duplicate rows train/test | Not found | 0 duplicates; clean split |

**Critical concern:** The final model training (cell `6cec901f`) concatenates `X_train_sub` + `X_val` and re-fits SMOTE on this expanded set. This means the validation set information indirectly enters the final model through SMOTE synthetic examples. This is a **minor but real** leakage concern, though the test set remains completely independent.