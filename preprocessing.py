"""
preprocessing.py
-----------------
Shared preprocessing logic for the Loan Approval Predictor.
Used by both the training script (train_model.py) and the
Streamlit app (app/streamlit_app.py) to ensure consistent
transformations between training and inference.
"""

import numpy as np
import pandas as pd

CATEGORICAL_COLS = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
NUMERICAL_COLS = ["Dependents", "ApplicantIncome", "CoapplicantIncome",
                   "LoanAmount", "Loan_Amount_Term", "Credit_History"]

FEATURE_ORDER = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
    "Credit_History", "Property_Area", "Total_Income", "Loan_To_Income"
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features: Total_Income and Loan_To_Income ratio."""
    df = df.copy()
    df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    # Loan_To_Income: requested loan (in thousands) relative to annual total income
    df["Loan_To_Income"] = df["LoanAmount"] * 1000 / (df["Total_Income"] * 12 + 1)
    return df


def clean_and_impute(df: pd.DataFrame, medians: dict = None, modes: dict = None):
    """
    Cleans missing values.
    If medians/modes are provided (inference time), use them.
    Otherwise (training time), compute and return them for reuse.
    """
    df = df.copy()

    fitted_medians = {}
    fitted_modes = {}

    for col in ["Dependents", "LoanAmount", "Loan_Amount_Term", "Credit_History"]:
        if medians is not None and col in medians:
            fill_val = medians[col]
        else:
            fill_val = df[col].median()
            fitted_medians[col] = fill_val
        df[col] = df[col].fillna(fill_val)

    for col in ["Gender", "Married", "Self_Employed"]:
        if modes is not None and col in modes:
            fill_val = modes[col]
        else:
            fill_val = df[col].mode()[0]
            fitted_modes[col] = fill_val
        df[col] = df[col].fillna(fill_val)

    if medians is None:
        medians = fitted_medians
    if modes is None:
        modes = fitted_modes

    return df, medians, modes


def build_preprocessed_frame(raw_df: pd.DataFrame, medians: dict = None, modes: dict = None):
    """Full preprocessing: impute -> engineer features. Returns df + fitted params."""
    df, medians, modes = clean_and_impute(raw_df, medians, modes)
    df = engineer_features(df)
    return df, medians, modes
