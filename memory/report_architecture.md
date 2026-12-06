---
name: report-architecture
description: Project architecture analysis and file inventory
metadata:
  type: project
---
# Bank Customer Churn Prediction - Project Architecture

## File Inventory (excluding .git, __pycache__, venvs)

| File | Size | Purpose |
|------|------|---------|
| `data/Churn_Modelling.csv` | 684KB | Raw dataset with 10,000 rows, 14 columns including RowNumber, CustomerId, Surname, demographics, financials, and Exited target |
| `notebooks/bank_customer_churn_prediction.ipynb` | 683KB | Main Jupyter notebook with full ML workflow (92 cells) |
| `models/churn_model.joblib` | 29.9MB | Serialized Random Forest model pipeline with preprocessing |
| `app/streamlit_app.py` | 337 bytes | Empty JSON notebook container (actual UI logic not found as standalone .py) |
| `src/train.py` | 337 bytes | Empty JSON notebook container |
| `images/dt_feature_importance.png` | 60KB | Decision Tree feature importance chart |
| `images/rf_feature_importance.png` | 61KB | Random Forest feature importance chart |
| `notebooks/images/feature_importance.png` | 137KB | Generic feature importance chart |
| `README.MD` | 14KB | Project documentation |
| `requirements.txt` | 94 bytes | Pinned dependencies: pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn, joblib, streamlit, jupyter |
| `.gitignore` | 0 bytes | **EMPTY** - no exclusions configured |

## Project Components Connection

1. **Notebook** (`notebooks/bank_customer_churn_prediction.ipynb`): Contains the complete end-to-end ML workflow - EDA, preprocessing, model training with SMOTE, hyperparameter tuning, evaluation, feature importance, and model persistence.

2. **Training script** (`src/train.py`): Currently an empty JSON container (337 bytes = just notebook metadata). No standalone training script exists.

3. **Streamlit app** (`app/streamlit_app.py`): Also an empty JSON container. No functional web application exists from this file alone.

4. **Saved model** (`models/churn_model.joblib`): Serialized Random Forest pipeline (29.9MB). The actual pipeline steps and feature configuration are embedded within.

5. **Dependencies** (`requirements.txt`): Lists core ML stack but versions are unpinned (no version specifiers).

6. **Documentation** (`README.MD`): Comprehensive project overview, workflow description, and usage instructions.

## Notebook-to-Artifact Flow

Notebook cells flow sequentially:
- Data loading → EDA → Feature/target separation → Train/test split (80/20 stratified) → Preprocessing pipelines → Model training (Logistic Regression + SMOTE, Decision Tree + SMOTE, Random Forest + SMOTE) → Hyperparameter tuning → Validation split from training data → Final model training on combined train+validation → Test evaluation → Feature importance → Model persistence via joblib