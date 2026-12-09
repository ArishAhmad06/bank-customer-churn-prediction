"""
Standalone training script for Bank Customer Churn Prediction.

Reproduces the notebook workflow using imblearn Pipeline:
preprocessing -> SMOTE -> classifier.
Saves model as models/churn_model_v2.joblib (never overwrites original).
"""

import logging
import json
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn.metrics as metrics
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer   ## imputation
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler   ## scaling
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_data(data_path: Path) -> pd.DataFrame:
    """Load the churn modelling dataset."""
    logger.info("Loading data from %s", data_path)
    df = pd.read_csv(data_path)
    logger.info("Loaded %d rows, %d columns", *df.shape)
    return df


def prepare_features_target(df: pd.DataFrame):
    """
    Drop identifier columns and separate features/target.

    Drops: RowNumber, CustomerId, Surname (not predictive)
    Target: Exited (binary: 1 = churn, 0 = stay)
    """
    drop_cols = ["RowNumber", "CustomerId", "Surname"]
    X = df.drop(columns=drop_cols + ["Exited"])
    y = df["Exited"]
    logger.info("Features shape: %s, Target shape: %s", X.shape, y.shape)
    logger.info("Feature columns: %s", list(X.columns))
    return X, y


def stratified_split(X, y, test_size=0.2, random_state=42):
    """
    Stratified 80/20 train/test split preserving class distribution.

    Churn rate ~20.37% → stratification ensures both splits have same ratio.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(
        "Train: %d (churn=%.2f%%), Test: %d (churn=%.2f%%)",
        len(X_train), y_train.mean() * 100,
        len(X_test), y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


# feature-constant lists
NUMERIC_FEATURES = [
    "CreditScore", 
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts", 
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary"         
]

CATEGORICAL_FEATURES = [
    "Geography",
    "Gender"
]


def build_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                )   
            )  
        ]
    )


    preprocessor = ColumnTransformer(
        transformers = [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
        ]
    )

    return preprocessor

def build_pipeline(preprocessor):
    imb_pipeline = ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=1
            ))
        ]
    )
    return imb_pipeline


# Calculate Evaluation Metrics
def calculate_metrics(y_true, y_pred, y_proba):

    return {
        "accuracy": metrics.accuracy_score(y_true, y_pred),

        "precision": metrics.precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": metrics.recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1": metrics.f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "roc_auc": metrics.roc_auc_score(
            y_true,
            y_proba
        ),

        "pr_auc": metrics.average_precision_score(
            y_true,
            y_proba
        )
    }


def main():
    # Resolve data path relative to this script's location
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "Churn_Modelling.csv"


    #1. Load and prepare data
    df = load_data(data_path)
    X, y = prepare_features_target(df)

    #2. Train-test split
    X_train, X_test, y_train, y_test = stratified_split(X, y)

    
    #3. Build the complete ML pipeline
    preprocessor = build_preprocessor()

    pipeline = build_pipeline(preprocessor)


    #4. 5-fold cross-validation on training data only
    cv = StratifiedKFold(n_splits=5, random_state=42, shuffle=True)

    cv_metrics = {
        "accuracy":[],
        "precision":[],
        "recall":[],
        "f1":[],
        "roc_auc":[],
        "pr_auc":[]
    }
    logger.info("Starting 5-Fold Cross-Validation")
    oof_true = []
    oof_proba = []


    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train),start=1):
        X_train_fold, X_val_fold = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]

        # Fit pipeline on this fold's training data only
        pipeline.fit(X_train_fold, y_train_fold)

        # prediction
        y_val_pred = pipeline.predict(X_val_fold)
        
        # Probability prediction for churn class
        y_val_proba = pipeline.predict_proba(X_val_fold)[:,1]

        oof_true.extend(y_val_fold.to_numpy())
        oof_proba.extend(y_val_proba)

        # calculate all metrics
        fold_results = calculate_metrics(
            y_val_fold,
            y_val_pred,
            y_val_proba
        )

        # store metrics
        for metric_name, score in fold_results.items():
            cv_metrics[metric_name].append(score)

        # Display fold results
        print(f"\nFold {fold}")

        for metric_name, score in fold_results.items():
            print(f"{metric_name}: {score:.4f}")
            

     # 5. Cross-Validation Summary
    print("\n" + "=" * 45)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 45)

    for metric_name, scores in cv_metrics.items():

        mean_score = np.mean(scores)
        std_score = np.std(scores)

        print(
            f"{metric_name}: "
            f"{mean_score:.4f} ± {std_score:.4f}"
        )

    oof_true = np.asarray(oof_true)
    oof_proba = np.asarray(oof_proba)
    
    print("\nOOF Prediction Verification")
    print("Actual labels:", len(oof_true))
    print("Predicted probabilities:", len(oof_proba))


    # 6. Train final model on the complete training dataset
    logger.info("Training final model on complete training data")

    pipeline.fit(X_train, y_train)

    # 7. Evaluate on testing data
    y_test_pred = pipeline.predict(X_test)
            
    # Probability prediction for churn class
    y_test_proba = pipeline.predict_proba(X_test)[:,1]
    
    # calculate all metrics            
    test_results = calculate_metrics(
        y_test,
        y_test_pred,
        y_test_proba
    )
    
    print("\n" + "=" * 45)
    print("FINAL TEST RESULTS")
    print("=" * 45)

    for metric_name, score in test_results.items():
        print(f"{metric_name}: {score:.4f}")

    # 8. Save metrics and model
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)

    metrics_path = models_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(test_results, f, indent=4)
    logger.info(f"Metrics saved to {metrics_path}")

    model_path = models_dir / "churn_model_v2.joblib"
    joblib.dump(pipeline, model_path)
    logger.info(f"Model saved to {model_path}")



if __name__ == "__main__":
    main()


