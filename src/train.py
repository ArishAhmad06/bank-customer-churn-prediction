"""
Standalone training script for Bank Customer Churn Prediction.

Reproduces the notebook workflow using imblearn Pipeline:
preprocessing -> SMOTE -> classifier.
Saves model as models/churn_model_v2.joblib (never overwrites original).
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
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


## Build the Preprocessor function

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


def main():
    # Resolve data path relative to this script's location
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "Churn_Modelling.csv"

    df = load_data(data_path)
    X, y = prepare_features_target(df)
    X_train, X_test, y_train, y_test = stratified_split(X, y)

    
    # Create the preprocessor
    preprocessor = build_preprocessor()

    # Build the complete ML pipeline
    pipeline = build_pipeline(preprocessor)

    # Train the pipeline on training data
    pipeline.fit(X_train, y_train)

    # Evaluate on testing data
    test_score = pipeline.score(X_test, y_test)

    print("Test set accuracy:", test_score)

if __name__ == "__main__":
    main()


