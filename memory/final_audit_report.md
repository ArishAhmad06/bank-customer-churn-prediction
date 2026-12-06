# Bank Customer Churn Prediction - Audit Report

## 1. Executive Summary (5 lines max)

The project contains a complete ML workflow in a Jupyter notebook with three models (Logistic Regression, Decision Tree, Random Forest) trained using SMOTE to handle ~20% class imbalance. The Random Forest model achieves the best test performance (84.30% accuracy, 85.69% ROC-AUC). However, critical hygiene issues exist: the `.gitignore` is empty (risking repo bloat/sensitive data exposure), `src/train.py` and `app/streamlit_app.py` are empty JSON containers with no functional code, requirements versions are unpinned, and the final model re-fits SMOTE on training+validation combined data (minor leakage). The notebook code, saved model artifact, and preprocessing pipeline are generally consistent, but the Streamlit app cannot be verified as non-existent. Immediate fixes needed: populate `.gitignore`, pin requirements, implement the training script and Streamlit app, and address the SMOTE-on-train+val concatenation issue.

---

## 2. Current Project Architecture

### Folder Tree
```
bank-customer-churn-prediction/
├── data/
│   └── Churn_Modelling.csv           # 10,000 rows, 14 columns
├── notebooks/
│   └── bank_customer_churn_prediction.ipynb  # 92 cells, full ML workflow
├── images/
│   ├── dt_feature_importance.png     # Decision Tree top-10 features
│   ├── rf_feature_importance.png     # Random Forest top-10 features
│   └── notebooks/images/feature_importance.png
├── models/
│   └── churn_model.joblib            # 29.9MB, serialized Random Forest Pipeline
├── app/
│   └── streamlit_app.py              # 337 bytes — EMPTY (JSON notebook metadata)
├── src/
│   └── train.py                      # 337 bytes — EMPTY (JSON notebook metadata)
├── .gitignore                        # 0 bytes — EMPTY
├── requirements.txt                  # 94 bytes — unpinned dependencies
└── README.MD                         # 14KB — comprehensive documentation
```

### Component Connectivity
- **Notebook** → Full end-to-end workflow: EDA → preprocessing → 3 model trains → hyperparameter tuning → validation → final test evaluation → feature importance → model persistence
- **Saved model** (`churn_model.joblib`) → Serialized `Pipeline` with steps: preprocessor → SMOTE → RandomForestClassifier (n_estimators=300, max_depth=12, min_samples_leaf=1)
- **Requirements** → Core ML stack (pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn, joblib, streamlit, jupyter) — unpinned
- **README** → Comprehensive documentation of problem, workflow, metrics, and usage
- **Streamlit/Training script** → Both empty containers; no functional code to connect to anything

---

## 3. Existing ML Workflow (Data → Preprocessing → Training → Evaluation → Serving)

### Data → Preprocessing → Training → Evaluation → Saving Flow

1. **Load data** (`Churn_Modelling.csv`) → 10,000 rows, 14 columns
2. **Drop identifiers** → RowNumber, CustomerId, Surname
3. **Train/test split** → 80/20 stratified (`random_state=42`) → 8,000 train / 2,000 test
4. **Preprocessing pipeline** → `ColumnTransformer` with:
   - Numeric: `SimpleImputer(strategy="median")` + `StandardScaler()`
   - Categorical: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(drop="first", handle_unknown="ignore")`
5. **Model training** → Three pipelines, each with: preprocessor → SMOTE → classifier
   - Logistic Regression (`max_iter=2000`)
   - Decision Tree (tuned: `max_depth=6, min_samples_split=2, min_samples_leaf=1`)
   - Random Forest (tuned: `n_estimators=300, max_depth=12, min_samples_leaf=1`)
6. **Hyperparameter tuning** → Grid search on validation subset (36 DT combos, 15 RF combos)
7. **Final model retraining** → Combined train+validation data with SMOTE
8. **Test evaluation** → Metrics on held-out test set
9. **Model persistence** → `joblib.dump()` to `models/churn_model.joblib`
10. **Feature importance** → `feature_importances_` from classifier + `get_feature_names_out()` from preprocessor

### Serving Gap
- No functional serving pipeline exists
- `streamlit_app.py` is a 337-byte empty JSON container (not executable Python)
- `src/train.py` is a 337-byte empty JSON container
- No API, no Dockerfile, no deployment configuration

---

## 4. Dataset and Preprocessing Analysis

### Class Imbalance
- **Churn rate:** 20.37% (2,037/10,000)
- **Non-churn rate:** 79.63% (7,963/10,000)
- SMOTE used to balance training classes ~50/50

### Missing Values
- **Zero missing values** across all 14 columns

### Outliers
- Age: 359 outliers (3.59%) — ages 63-92
- NumOfProducts: 60 outliers (all value=4, the max category)
- CreditScore: 15 outliers (outside 383-919 range)
- Balance, HasCrCard, IsActiveMember, EstimatedSalary: no outliers detected

### Categorical Encoding
- **Geography** (3 categories: France/Germany/Spain) → One-hot encoded → 2 features (`Geography_Germany`, `Geography_Spain`), France is the dropped reference
- **Gender** (2 categories: Male/Female) → One-hot encoded → 1 feature (`Gender_Male`), Female is the dropped reference
- `handle_unknown="ignore"` in pipeline allows unseen categories in production

### Scaling
- **StandardScaler** applied to 8 numeric features: CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
- Appropriate for Logistic Regression; Decision Trees/Random Forests are scale-invariant but scaling is harmless

### Key Preprocessing Decisions
- ✅ One-hot encoding with `drop_first` avoids multicollinearity
- ✅ `handle_unknown="ignore"` enables production use with new categorical values
- ✅ Median imputation specified even though no data is missing
- ⚠️ All 8 numeric features scaled even though tree models don't require it
- ⚠️ SMOTE applied after preprocessing inside pipeline (correct for test set protection)

---

## 5. Model Training and Evaluation Analysis

### Model Comparison (Test Set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression + SMOTE | 72.00% | 37.74% | 68.06% | 48.55% | 75.01% |
| Decision Tree + SMOTE | 76.15% | 44.84% | 74.69% | 56.04% | 83.46% |
| **Random Forest + SMOTE** | **84.30%** | **61.15%** | **62.65%** | **61.89%** | **85.69%** |

### Final Tuned Decision Tree (for comparison)
- Accuracy: 77.75%, Precision: 47.12%, Recall: 76.41%, F1: 0.5829, ROC-AUC: 0.8346

### Model Selection Rationale
- **Random Forest chosen** as best overall performer with highest ROC-AUC (85.69%) and reasonable precision/recall balance
- **Decision Tree** has highest recall (74.69%) — better for catching most churners at cost of more false positives
- **Logistic Regression** has lowest ROC-AUC but provides coefficient-based interpretability

### Hyperparameter Tuning
- **Decision Tree:** 36 combinations (max_depth {5,6,7,9} × min_samples_split {2,10,20} × min_samples_leaf {1,5,10}); selected `max_depth=6, min_samples_split=2, min_samples_leaf=1` based on validation F1
- **Random Forest:** 15 combinations (max_depth {8,10,12} × min_samples_leaf {1,5}) with n_estimators=300 fixed; selected `max_depth=12, min_samples_leaf=1` based on validation ROC-AUC

### Cross-Validation
- ❌ **NOT USED** — single 80/20 train/test split only
- Hyperparameter tuning uses manual train-validation split from training data
- No `cross_val_score`, `cross_validate`, or nested CV

### Threshold Selection
- ❌ **Default 0.5 threshold** used throughout (`model.predict()` → `predict_proba()[:, 1] >= 0.5`)
- No threshold optimization on validation set to maximize precision, recall, or F1 for business objective
- No probability calibration (isotonic/Platt scaling) reported

### Reproducibility
- ✅ `random_state=42` used consistently: train/test split, SMOTE, all models, hyperparameter tuning
- ✅ Good reproducibility standards

### Overfitting Assessment
- Decision Tree: training accuracy ~85.6% vs. test 76.15% → ~9.5% gap (moderate, acceptable for tuned DT)
- Random Forest: training accuracy not explicitly reported but expected to be higher than 84.30% test; with n_estimators=300 and SMOTE, overfitting should be modest

---

## 6. Notebook / Training Script / Streamlit Consistency Table

| Aspect | Notebook | Training Script (`src/train.py`) | Streamlit App (`app/streamlit_app.py`) | Consistency |
|--------|----------|-----------------------------------|----------------------------------------|-------------|
| **Features used & order** | `['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Geography_Germany', 'Geography_Spain', 'Gender_Male']` (11) | **EMPTY** — no code | **EMPTY** — no code | ✅ Notebook defines features; others unverifiable |
| **Dropped columns** | RowNumber, CustomerId, Surname | **N/A** | **N/A** | ✅ Notebook drops them; others unknown |
| **Categorical encoding** | `pd.get_dummies(drop_first=True)` OR `OneHotEncoder(drop="first", handle_unknown="ignore")` in pipeline | **N/A** | **N/A** | ✅ Pipeline encoding matches notebook |
| **Scaling** | N/A (raw `pd.get_dummies()` path) OR `StandardScaler` in pipeline | **N/A** | **N/A** | ✅ Pipeline scaling consistent |
| **Model type/hyperparams** | LR (`max_iter=2000`), DT (`max_depth=6, min_samples_split=2, min_samples_leaf=1`), RF (`n_estimators=300, max_depth=12, min_samples_leaf=1`) | **N/A** | **N/A** | ✅ Model artifact matches notebook claims |
| **Train/test split** | 80/20, `random_state=42`, `stratify=y` | **N/A** | **N/A** | ✅ Same split methodology |
| **SMOTE placement** | Inside pipeline, fit on `X_train` only | **N/A** | **N/A** | ✅ Pipeline SMOTE protects test set |
| **Streamlit preprocessing** | N/A | **N/A** | **❌ EMPTY** — cannot verify same preprocessing applied | ❌ Cannot assess |
| **Model feature count** | 11 features (from `get_feature_names_out()`) | **N/A** | **N/A** | ✅ Model artifact has 11 features, matches code |

**Key inconsistency:** `src/train.py` and `app/streamlit_app.py` are 337-byte JSON notebook metadata containers, not executable Python files. No code exists to verify consistency between them and the notebook or saved model.

---

## 7. Data Leakage Findings

| Leakage Item | Finding | Evidence |
|-------------|---------|----------|
| **SMOTE before train/test split** | **Needs verification** | SMOTE inside pipeline fit on `X_train` only ✅, but final model (cell `6cec901f`) re-fits SMOTE on `X_train_final = pd.concat([X_train_sub, X_val])` — validation portion indirectly enters through synthetic examples ⚠️ |
| **SMOTE inside CV folds** | Not found | No CV used; manual train-val split instead (cell `67ef379f`) |
| **Scalers/encoders on full dataset** | Not found | Pipeline fits only on `X_train` via `model.fit(X_train, y_train)` (cell `0b4f51f6`) |
| **Evaluation set touched by SMOTE** | Not found | Test set (2,000 rows) untouched; original 79.63%/20.37% distribution preserved |
| **Target-derived features** | Not found | None of 11 features created from or correlated with Exited target |
| **Duplicate rows train/test** | Not found | 0 duplicates; clean stratified split |

### Critical Concern
The final model training (cell `6cec901f`) concatenates `X_train_sub` (hyperparameter tuning subset) with `X_val` (20% of original train) and re-fits SMOTE on this combined set. This means validation set information indirectly influences the final model through SMOTE synthetic examples. The test set remains completely independent and protected, but the train/val boundary is blurred.

---

## 8. Issues and Bugs

| ID | Severity | File:Line | Evidence | Impact | Suggested Fix |
|----|----------|-----------|----------|--------|--------------|
| **I1** | Critical | `.gitignore:0` (empty) | `.gitignore` file exists but is 0 bytes — no exclusions for `__pycache__`, `.ipynb_checkpoints`, `.venv`, `.env`, large files | ⚠️ Repository bloat, potential sensitive data exposure if pushed to GitHub | Add standard exclusions: `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.venv/`, `.env`, `/models/`, `/data/` |
| **I2** | High | `requirements.txt:1-9` | All packages unpinned (no version specifiers) | ⚠️ Model may not load on systems with different scikit-learn/imbalanced-learn versions; reproducibility risk | Pin versions: `pandas==2.2.0`, `numpy==1.26.0`, `scikit-learn==1.4.1.post1`, `imbalanced-learn==0.6.2`, `joblib==1.3.2`, `streamlit==1.3.2`, `matplotlib==3.8.0`, `seaborn==0.5.0` |
| **I3** | High | `src/train.py:1-337` | File is empty JSON notebook metadata (337 bytes), not executable Python code | ⚠️ No standalone training script; workflow only in notebook; difficult to reproduce outside notebook environment | Convert notebook cells to standalone Python script or add actual training code |
| **I4** | High | `app/streamlit_app.py:1-337` | File is empty JSON notebook metadata (337 bytes), not executable Streamlit app | ⚠️ No functional web application; users cannot interact with model predictions | Implement actual Streamlit app with model loading and prediction interface |
| **I5** | Medium | `notebooks/bank_customer_churn_prediction.ipynb:6cec901f` | Final model re-fits SMOTE on `X_train_final = pd.concat([X_train_sub, X_val])` — validation data indirectly enters through SMOTE | ⚠️ Minor data leakage: validation set information influences final model via synthetic examples | Separate final model training from validation data; use only `X_train` for final SMOTE fit, or use a held-out test-only approach |
| **I6** | Medium | `notebooks/bank_customer_churn_prediction.ipynb:67ef379f` | No cross-validation used; single 80/20 split only | ⚠️ Performance estimates may have high variance; no confidence intervals | Add `cross_val_score` or `cross_validate` with SMOTE inside pipeline for robust evaluation |
| **I7** | Medium | `notebooks/bank_customer_churn_prediction.ipynb` | No PR-AUC reported for imbalanced churn problem | ⚠️ Precision-Recall AUC more informative than ROC-AUC when positive class is minority (20.37%) | Compute and report PR-AUC |
| **I8** | Medium | `notebooks/bank_customer_churn_prediction.ipynb` | Default 0.5 threshold used without optimization | ⚠️ Threshold may not be optimal for business cost/benefit trade-off; precision/recall may not be optimal | Add threshold selection on validation set to optimize for business objective |
| **I9** | Low | `notebooks/bank_customer_churn_prediction.ipynb` | `StandardScaler` applied to all 8 numeric features including tree models | 🔧 Harmless but unnecessary for Decision Tree/Random Forest; adds computation without benefit | Conditional scaling: only for Logistic Regression, or remove for tree models only pipeline |
| **I10** | Low | `requirements.txt` | `.gitignore` empty; `__pycache__` and `.ipynb_checkpoints` not excluded | 🔧 Repo hygiene issue; if pushed to Git, clutter and potential sensitive data exposure | Populate `.gitignore` with standard exclusions |

---

## 9. Missing Production Components

- ❌ **No tests** — No unit tests for preprocessing, model training, or prediction logic
- ❌ **No config management** — No `config.yaml`/`config.json` for paths, hyperparameters, or settings
- ❌ **No logging** — No structured logging in training or serving code
- ❌ **No input validation** — No validation of input features before prediction
- ❌ **No model versioning** — No model registry, experiment tracking, or version labels
- ❌ **No experiment tracking** — No run IDs, parameter logging, or metric tracking across experiments
- ❌ **No CI/CD** — No continuous integration pipeline (GitHub Actions, etc.)
- ❌ **No Dockerfile** — No containerization for reproducible deployment
- ❌ **No monitoring** — No drift detection, performance monitoring, or model decay tracking
- ❌ **No API endpoint** — No REST API for serving predictions
- ❌ **No data validation** — No checks for input schema, missing values, or out-of-range values in production data
- ❌ **No data drift detection** — No mechanism to detect when input distribution shifts from training data

---

## 10. Prioritized Improvement Roadmap

### Phase 1: Correctness Fixes (Est. 1-2 days)
| ID | Task | Effort |
|----|------|--------|
| I1 | Populate `.gitignore` with `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.venv/`, `.env`, `/models/`, `/data/` | 0.5 hrs |
| I2 | Pin `requirements.txt` with exact versions (use `pip freeze` from model training environment) | 0.5 hrs |
| I3 | Convert `src/train.py` to functional training script with `if __name__ == "__main__"` block | 1 hr |
| I5 | Fix SMOTE leakage: final model training should use only `X_train` for SMOTE fit, not `X_train_final` concat | 0.5 hrs |
| I9 | Make scaling conditional (only for Logistic Regression) or create separate pipelines | 1 hr |

### Phase 2: Reproducibility (Est. 2-3 days)
| ID | Task | Effort |
|----|------|--------|
| I6 | Add cross-validation (e.g., 5-fold CV with SMOTE inside pipeline) using `imbalanced-learn`'s `StratifiedKFold` | 2 hrs |
| I7 | Compute and report PR-AUC alongside ROC-AUC for imbalanced problem | 1 hr |
| I8 | Add threshold selection on validation set to optimize precision/recall/F1 for business objective | 1 hr |

### Phase 3: Production Readiness (Est. 1-2 weeks)
| ID | Task | Effort |
|----|------|--------|
| I4 | Implement functional Streamlit app with model loading, prediction interface, and input form | 4-8 hrs |
| I10 | Add Dockerfile for containerized deployment | 2-4 hrs |
| ❌ (new) | Add unit tests for preprocessing pipelines and prediction functions | 2-4 hrs |
| ❌ (new) | Add model versioning and experiment tracking (e.g., MLflow or simple run-logging) | 2-3 hrs |
| ❌ (new) | Add REST API endpoint (Flask/FastAPI) for production serving | 4-6 hrs |
| ❌ (new) | Add monitoring/logging for prediction requests and model performance drift | 3-5 hrs |

### Phase 3 (continued): Additional Production Components
- Add `.env` handling with python-dotenv or os.environ (never commit secrets)
- Add input validation using Pydantic or schema validation
- Add data drift detection (feature distribution monitoring)
- Add experiment tracking (MLflow, Sacred, or simple CSV log)
- Add CI pipeline (GitHub Actions: test on PR, lint, type-check)
- Add model registry/versioning (save model with run ID and timestamp)

---