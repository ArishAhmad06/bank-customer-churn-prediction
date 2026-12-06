---
name: report-summary-for-user
description: Summary of findings and requested approval
metadata:
  type: reference
---
# Audit Report Summary & Requested Approval

## Executive Summary
The Bank Customer Churn Prediction project has a solid ML foundation in the Jupyter notebook but contains several critical hygiene and correctness issues that need addressing before production use.

## Key Findings

### ✅ Strengths
- Comprehensive README documentation
- Consistent `random_state=42` throughout
- Model artifact (`churn_model.joblib`) is consistent with notebook code
- Proper SMOTE placement inside pipeline (test set protected)
- Stratified 80/20 train/test split
- Three models evaluated and compared
- Feature importance extracted correctly

### ⚠️ Critical Issues (must fix before production)
1. **`.gitignore` is EMPTY** (0 bytes) — risk of repo bloat/sensitive data exposure
2. **`src/train.py` and `app/streamlit_app.py` are empty JSON containers** (337 bytes each) — no functional code
3. **`requirements.txt` unpinned** — version compatibility risk for model loading
4. **Final model re-fits SMOTE on train+val concat** (minor data leakage)
5. **No cross-validation** used for robust evaluation
6. **Default 0.5 threshold** without optimization for imbalanced problem

### ❌ Production Gaps
- No tests, no CI/CD, no Dockerfile, no API, no monitoring
- No experiment tracking or model versioning
- No input validation or data drift detection

## Recommended Changes (Phase 1)

| ID | Change | File | Effort |
|----|--------|------|--------|
| I1 | Populate `.gitignore` | `.gitignore` | 0.5 hrs |
| I2 | Pin `requirements.txt` | `requirements.txt` | 0.5 hrs |
| I3 | Implement `src/train.py` as functional script | `src/train.py` | 1 hr |
| I5 | Fix SMOTE leakage in final model training | `notebook` | 0.5 hrs |
| I9 | Make scaling conditional | `notebook` | 1 hr |

## Requested Approval

**Before I make any changes, I need your explicit approval on the following:**

1. **Approve `.gitignore` population** — I will add standard exclusions (`__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.venv/`, `.env`, `/models/`, `/data/`)

2. **Approve `requirements.txt` pinning** — I will add version specifiers. Should I:
   - (a) Use exact versions from `pip freeze` in the current environment, or
   - (b) Use reasonable default versions compatible with the code, or
   - (c) Leave unpinned but add a `constraints` file instead?

3. **Approve `src/train.py` implementation** — I will convert notebook cells to a standalone training script. Should I:
   - (a) Create a complete script that reproduces the notebook's full workflow, or
   - (b) Create a minimal script that just trains and saves the model?

4. **Approve SMOTE leakage fix** — I will modify the notebook so the final model (cell `6cec901f`) trains SMOTE only on `X_train`, not on `X_train_final` concat with validation data.

5. **Approve Streamlit app implementation** — After Phase 1, should I proceed to implement the Streamlit app in `app/streamlit_app.py` as Phase 3 work?

Please reply with your approval for each item (1-5), and I will proceed with the changes. Alternatively, if you want to discuss any item before approving, let me know.