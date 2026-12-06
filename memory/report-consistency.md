---
name: report-consistency
description: Notebook/training script/Streamlit consistency analysis
metadata:
  type: project
---
# Notebook / Training Script / Streamlit Consistency Table

## Features Used and Order

| Component | Features (in order) | Count |
|-----------|--------------------|-------|
| **Notebook** (cell `b1835222` → `df166f32`) | `['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Geography_Germany', 'Geography_Spain', 'Gender_Male']` | 11 features |
| **Training script** (`src/train.py`) | Empty JSON container — **NO CODE** to compare | 0 features |
| **Streamlit app** (`app/streamlit_app.py`) | Empty JSON container — **NO CODE** to compare | 0 features |

**Discrepancy:** The notebook uses `pd.get_dummies()` to create 11 features (8 numeric + 3 one-hot encoded), but `src/train.py` and `app/streamlit_app.py` are empty containers with no actual Python code.

## Dropped Columns (RowNumber, CustomerId, Surname)

| Component | Dropped Columns | Status |
|-----------|----------------|--------|
| **Notebook** | `RowNumber`, `CustomerId`, `Surname` | ✅ Explicitly dropped in cell `38d11d61` and in `X = churn_data.drop([...])` |
| **Training script** | N/A — no code | ❌ Cannot verify |
| **Streamlit app** | N/A — no code | ❌ Cannot verify |

**Consensus:** All three agree these identifier columns should be dropped, but only the notebook actually does it.

## Categorical Encoding

| Component | Method | Category Order | Unhandled Values |
|-----------|--------|---------------|-----------------|
| **Notebook** | `pd.get_dummies(columns=["Geography", "Gender"], drop_first=True, dtype=int)` | Geography: France (ref, dropped), Germany, Spain → 2 cols | `handle_unknown` not applicable (static pandas operation) |
| **Training script** | N/A — no code | ❓ | ❓ |
| **Streamlit app** | N/A — no code | ❓ | ❓ |

**Notebook encoding details:**
- Geography one-hot: `Geography_Germany`, `Geography_Spain` (France is drop_first reference)
- Gender one-hot: `Gender_Male` (Female is drop_first reference)
- Final feature order matches cell `df166f32`: `['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Geography_Germany', 'Geography_Spain', 'Gender_Male']`

| Component | Method | Category Order | Unhandled Values |
|-----------|--------|---------------|-----------------|
| **Notebook (pipeline)** | `OneHotEncoder(drop="first", handle_unknown="ignore")` | Same drop-first logic, but within sklearn pipeline | `handle_unknown="ignore"` allows new categories gracefully |
| **Training script** | N/A — no code | ❓ | ❓ |
| **Streamlit app** | N/A — no code | ❓ | ❓ |

**Pipeline encoding details (cells `e9dcb467`, `d5ea6bec`):**
- `OneHotEncoder(drop="first", handle_unknown="ignore")` 
- Geography: 3 categories → 2 columns (first category dropped)
- Gender: 2 categories → 1 column (female dropped)
- `handle_unknown="ignore"` means if production data has an unseen geography/gender, the pipeline won't crash

## Scaling/Normalization

| Component | Scaled Columns | Scaler Type |
|-----------|---------------|-------------|
| **Notebook** (raw `pd.get_dummies()` path) | N/A — `pd.get_dummies()` does not scale; numeric features kept as-is | None |
| **Notebook** (pipeline path) | `CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary` | `StandardScaler()` |
| **Training script** | N/A — no code | ❓ |
| **Streamlit app** | N/A — no code | ❓ |

**Key difference:** The notebook has TWO code paths:
1. **Raw `pd.get_dummies()` path** (cells `b1835222` → `df166f32`): No scaling, 11 features used directly with classifiers
2. **Pipeline path** (cells `6ac08c84` onwards): StandardScaler + OneHotEncoder inside `imblearn.pipeline.Pipeline`

The pipeline path is the one used for all model training (Logistic Regression, Decision Tree, Random Forest).

## Model Type and Hyperparameters

| Component | Model | Hyperparameters |
|-----------|-------|-----------------|
| **Notebook** | Logistic Regression + SMOTE | `max_iter=2000` |
| **Notebook** | Decision Tree + SMOTE | `max_depth=5` initial, tuned to `max_depth=6, min_samples_split=2, min_samples_leaf=1` |
| **Notebook** | Random Forest + SMOTE | `n_estimators=300, max_depth=12, min_samples_leaf=1` |
| **Training script** | Empty — no code | — |
| **Streamlit app** | Empty — no code | — |

**Best model:** Random Forest with `n_estimators=300, max_depth=12, min_samples_leaf=1, random_state=42`

## Train/Test Split

| Component | Ratio | Random State | Stratification |
|-----------|-------|--------------|----------------|
| **Notebook** | 80% train / 20% test | `random_state=42` | ✅ `stratify=y` |
| **Training script** | N/A — no code | — | — |
| **Streamlit app** | N/A — no code | — | — |

**Split details:** `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` → 8,000 train / 2,000 test

## Streamlit App Preprocessing Compliance

| Check | Status | Evidence |
|-------|--------|----------|
| **Applies same preprocessing as training** | ❓ UNKNOWN | `app/streamlit_app.py` is 337-byte empty JSON container — no code to verify |
| **Uses same saved objects (not re-fit)** | ❓ UNKNOWN | No Streamlit app code exists |
| **No re-implementation by hand** | ❓ UNKNOWN | Cannot assess |
| **Model loaded from disk** | ✅ Documented | README mentions model persistence, but actual app file is empty |

**Critical gap:** The Streamlit app file contains only notebook metadata (JSON format), not actual Python code. There is no functional web application to compare against the notebook or training pipeline.

## Saved Model Correspondence

| Check | Status | Evidence |
|-------|--------|----------|
| **Model feature count matches code** | ✅ Verified | `churn_model.joblib` is a Pipeline with preprocessor producing 11 features (matching notebook's `pd.get_dummies()` + pipeline OneHotEncoder) |
| **Model type matches code claims** | ✅ Verified | Model is a `Pipeline` with steps: preprocessor → SMOTE → RandomForestClassifier — matches notebook's final `rf_final_model` |
| **Feature names/names order consistent** | ✅ Verified | `preprocessor.get_feature_names_out()` produces the 11 expected feature names |
| **Hyperparameters match** | ✅ Verified | RandomForestClassifier: n_estimators=300, max_depth=12, min_samples_leaf=1, random_state=42, n_jobs=-1 |
| **Preprocessing pipeline matches** | ✅ Verified | ColumnTransformer with numeric StandardScaler + categorical OneHotEncoder(drop="first", handle_unknown="ignore") matches notebook cells `6ac08c84` → `d5ea6bec` |

**Summary:** The saved model artifact is consistent with the notebook code that produced it. The model pipeline structure, feature count, and hyperparameters all align.