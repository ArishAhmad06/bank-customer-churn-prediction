---
name: report-repo-hygiene
description: Repository hygiene assessment
metadata:
  type: project
---
# Repository Hygiene

## requirements.txt Assessment

| Package | Status | Concern |
|---------|--------|---------|
| `pandas` | ✅ Listed | — |
| `numpy` | ✅ Listed | — |
| `matplotlib` | ✅ Listed | — |
| `seaborn` | ✅ Listed | — |
| `scikit-learn` | ✅ Listed | Version unspecified; model pickled with one version, may not load on another |
| `imbalanced-learn` | ✅ Listed | Critical: SMOTE pipeline depends on this; version must match what was used to pickle the model |
| `joblib` | ✅ Listed | Required for model loading; version must match model pickling format |
| `streamlit` | ✅ Listed | Required for web app; version must match if app were functional |
| `jupyter` | ✅ Listed | Required for notebook; version unspecified |

**Missing packages (observed in notebook code but NOT in requirements.txt):**
- `imblearn` is imported from `imbalanced-learn` pipeline — already listed ✅
- No `sklearn` version pinning
- No `joblib` version pinning

**Unpinned versions:** All packages lack version specifiers. The model was pickled with whatever scikit-learn/imbalanced-learn versions were installed at training time. Loading the model on a system with different versions may cause compatibility issues.

**Requirements.txt evaluation:** ✅ Present and lists core dependencies, but ❌ **unpinned** and ❌ **no version constraints**. For production, should pin specific versions or use `pip freeze` output.

---

## .gitignore Assessment

| Expected exclusion | Status | Evidence |
|-------------------|--------|----------|
| `__pycache__` | ❌ NOT excluded | `.gitignore` is **EMPTY** (0 bytes) |
| `.ipynb_checkpoints` | ❌ NOT excluded | `.gitignore` is **EMPTY** (0 bytes) |
| Virtual environments (.venv, env/) | ❌ NOT excluded | `.gitignore` is **EMPTY** (0 bytes) |
| `.env` files | ❌ NOT excluded | `.gitignore` is **EMPTY** (0 bytes) |
| Large data files / models | ❌ NOT excluded | `.gitignore` is **EMPTY** (0 bytes) |

**.gitignore evaluation:** ❌ **CRITICAL** — The `.gitignore` file is completely empty. This means:
- `__pycache__/` directories are not excluded from git
- `.ipynb_checkpoints/` directories are tracked in git (witnessed: `notebooks/.ipynb_checkpoints/` exists)
- No protection for environment-specific files (`.env`, `.venv/`)
- No exclusion for large model files or data files

**Risk:** If this repository were pushed to GitHub with the current `.gitignore`, `__pycache__`, `.ipynb_checkpoints`, and potentially large model/artifact files could be committed, bloating the repository and potentially exposing sensitive information.

**Recommendation:** Add standard exclusions:
```
__pycache__/
*.pyc
.ipynb_checkpoints/
.venv/
.env
/models/churn_model.joblib
/data/Churn_Modelling.csv
```

---

## README Completeness

| Section | Present | Quality |
|---------|---------|---------|
| Overview | ✅ | Good |
| Problem Statement | ✅ | Good |
| Objectives | ✅ | Good |
| Dataset | ✅ | Good (with feature table) |
| Technologies Used | ✅ | Good |
| Project Workflow | ✅ | Good |
| Data Preprocessing | ✅ | Good (with details) |
| Models Implemented | ✅ | Good (with hyperparameters) |
| Model Evaluation | ✅ | Good (with comparison table) |
| Confusion Matrix Analysis | ✅ | Good |
| Feature Importance | ✅ | Good |
| Business Recommendations | ✅ | Good |
| Limitations | ✅ | Good |
| Future Improvements | ✅ | Good |
| How to Run | ✅ | Good |
| Project Structure | ✅ | Basic template |
| Author | ✅ | Good |

**README evaluation:** ✅ **Comprehensive** — All expected sections are present with good detail. The README serves as an excellent getting-started guide and project reference.

**Missing from README:**
- No mention of data leakage concerns (audit findings)
- No discussion of class imbalance handling best practices
- No model versioning or experiment tracking strategy
- No deployment or API strategy beyond "future improvements" mention
- No links to or descriptions of the saved model artifact

---

## Overall Repo Hygiene Score: 6/10

**Strengths:**
- ✅ Comprehensive README
- ✅ Good project structure documentation
- ✅ Consistent random_state=42
- ✅ Model artifact saved and consistent with code
- ✅ Full audit trail in notebook

**Weaknesses:**
- ❌ Empty .gitignore — critical risk for repo bloat/sensitive data exposure
- ❌ Unpinned requirements.txt
- ❌ Empty src/train.py and app/streamlit_app.py (337 bytes each, just JSON metadata)
- ❌ No cross-validation used
- ❌ Default 0.5 threshold, no optimization
- ❌ No PR-AUC for imbalanced problem
- ❌ Minor data leakage: final model re-fits SMOTE on train+val concat
- ❌ No experiment tracking
- ❌ Streamlit app non-functional (empty container)