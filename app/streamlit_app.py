import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model_v2.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
DATA_PATH = PROJECT_ROOT / "data" / "Churn_Modelling.csv"

st.set_page_config(page_title="Bank Churn Predictor", layout="wide")


@st.cache_resource
def load_model():
    """Load the trained pipeline once and cache it."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    """Load saved evaluation metrics from the full test set."""
    with open(METRICS_PATH, "r") as f:
        return json.load(f)


@st.cache_data
def get_test_data():
    """
    Reproduce the exact held-out test split from src/train.py.

    train.py used:
      - X, y = df.drop([RowNumber, CustomerId, Surname, Exited]), df["Exited"]
      - train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    With identical inputs and parameters, sklearn returns the same split.
    Customer identifiers (RowNumber, CustomerId, Surname) are dropped and
    never exposed in the UI.
    """
    df = pd.read_csv(DATA_PATH)
    drop_cols = ["RowNumber", "CustomerId", "Surname"]
    X = df.drop(columns=drop_cols + ["Exited"])
    y = df["Exited"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_test, y_test


def render_prediction_tab():
    """Manual customer prediction: input form + single prediction."""
    st.markdown(
        "Predict whether a customer is likely to leave the bank. "
        "Enter the customer's details in the sidebar and click **Predict**."
    )

    # Display saved metrics from the full test set
    try:
        metrics = load_metrics()
        st.subheader("📊 Model Performance (Full Test Set)")
        cols = st.columns(4)
        cols[0].metric("Accuracy", f"{metrics['accuracy']:.2%}")
        cols[1].metric("Precision", f"{metrics['precision']:.2%}")
        cols[2].metric("Recall", f"{metrics['recall']:.2%}")
        cols[3].metric("F1-Score", f"{metrics['f1']:.2%}")
    except Exception as e:
        st.error(f"Could not load metrics: {e}")

    # Sidebar input form
    st.sidebar.header("Customer Details")
    with st.sidebar.form("prediction_form"):
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        tenure = st.number_input("Tenure (Years)", min_value=0, max_value=10, value=5)
        balance = st.number_input("Account Balance", min_value=0.0, value=0.0)
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_cr_card = st.selectbox(
            "Has Credit Card?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
        )
        is_active_member = st.selectbox(
            "Is Active Member?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
        )
        estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

        submit_button = st.form_submit_button("Predict")

    if submit_button:
        try:
            model = load_model()

            # Exact feature names and order expected by the pipeline
            input_data = pd.DataFrame(
                [
                    {
                        "CreditScore": credit_score,
                        "Geography": geography,
                        "Gender": gender,
                        "Age": age,
                        "Tenure": tenure,
                        "Balance": balance,
                        "NumOfProducts": num_products,
                        "HasCrCard": has_cr_card,
                        "IsActiveMember": is_active_member,
                        "EstimatedSalary": estimated_salary,
                    }
                ]
            )

            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]

            st.subheader("Prediction Result")
            if prediction == 1:
                st.error(
                    f"⚠️ **High risk:** this customer is likely to churn "
                    f"(churn probability: {probability:.2%})"
                )
            else:
                st.success(
                    f"✅ **Low risk:** this customer is likely to stay "
                    f"(churn probability: {probability:.2%})"
                )
        except Exception as e:
            st.error(f"Error during prediction: {e}")


def render_evaluation_tab():
    """
    Sample evaluation on 20 random held-out test records.

    Clearly separate from the manual prediction tab: this compares model
    predictions against the actual Exited labels of real test records.
    """
    st.subheader("🧪 Sample Evaluation (20 Random Test Records)")
    st.warning(
        "**Note:** This is a *sample* evaluation on 20 random records from the "
        "held-out test set. The metrics below illustrate model behaviour on a "
        "small sample and are **not** the final model performance — see the "
        "full test-set metrics in the *Customer Prediction* tab for that."
    )
    st.caption(
        "These records were never used during model training: they come from "
        "the 20% stratified test split (random_state=42) held out before training."
    )

    if st.button("Run Sample Evaluation"):
        try:
            X_test, y_test = get_test_data()
            model = load_model()

            # Sample 20 records from the held-out test set
            sample_idx = X_test.sample(n=20, random_state=42).index
            X_sample = X_test.loc[sample_idx]
            y_sample = y_test.loc[sample_idx]

            preds = model.predict(X_sample)
            probs = model.predict_proba(X_sample)[:, 1]

            # Sample metrics
            st.markdown("#### Metrics on this sample")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{accuracy_score(y_sample, preds):.2%}")
            c2.metric("Precision", f"{precision_score(y_sample, preds, zero_division=0):.2%}")
            c3.metric("Recall", f"{recall_score(y_sample, preds, zero_division=0):.2%}")
            c4.metric("F1-Score", f"{f1_score(y_sample, preds, zero_division=0):.2%}")

            # Results table: actual vs predicted vs probability
            st.markdown("#### Record-level results")
            results_df = pd.DataFrame(
                {
                    "Actual Label": y_sample.to_numpy(),
                    "Predicted Label": preds,
                    "Churn Probability": np.round(probs, 4),
                    "Correct?": np.where(
                        y_sample.to_numpy() == preds, "✅ Correct", "❌ Incorrect"
                    ),
                }
            )
            results_df.index = range(1, len(results_df) + 1)
            st.dataframe(results_df, use_container_width=True)

            # Separate correct vs incorrect predictions
            correct_df = results_df[results_df["Correct?"] == "✅ Correct"]
            incorrect_df = results_df[results_df["Correct?"] == "❌ Incorrect"]

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"#### ✅ Correct predictions ({len(correct_df)})")
                if len(correct_df) > 0:
                    st.dataframe(correct_df, use_container_width=True)
                else:
                    st.info("No correct predictions in this sample.")
            with col_b:
                st.markdown(f"#### ❌ Incorrect predictions ({len(incorrect_df)})")
                if len(incorrect_df) > 0:
                    st.dataframe(incorrect_df, use_container_width=True)
                else:
                    st.info("No incorrect predictions in this sample.")

            # Confusion matrix
            st.markdown("#### Confusion matrix (this sample)")
            cm = confusion_matrix(y_sample, preds)
            cm_df = pd.DataFrame(
                cm,
                index=["Actual: Stay (0)", "Actual: Churn (1)"],
                columns=["Predicted: Stay (0)", "Predicted: Churn (1)"],
            )
            st.table(cm_df)

        except Exception as e:
            st.error(f"Error during sample evaluation: {e}")


def main():
    st.title("🏦 Bank Customer Churn Prediction")
    st.caption(
        "A machine learning app that predicts whether a bank customer is likely "
        "to leave, using a Random Forest pipeline trained with SMOTE."
    )

    tab1, tab2 = st.tabs(["👤 Customer Prediction", "🧪 Model Evaluation (Sample)"])

    with tab1:
        render_prediction_tab()

    with tab2:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
