"""
generate_dataset.py
--------------------
Generates a realistic SYNTHETIC loan approval dataset for the
Loan Approval Predictor project.

This is sample/simulated data created for learning and demonstration
purposes. It mimics the structure and statistical patterns of real-world
loan datasets (e.g. the well-known Kaggle "Loan Prediction" dataset) but
is NOT real applicant data.

Usage:
    python src/generate_dataset.py
Output:
    data/loan_data.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1200  # number of synthetic applicants


def generate_dataset(n=N):
    gender = np.random.choice(["Male", "Female"], size=n, p=[0.65, 0.35])
    married = np.random.choice(["Yes", "No"], size=n, p=[0.65, 0.35])
    dependents = np.random.choice([0, 1, 2, 3], size=n, p=[0.55, 0.2, 0.17, 0.08])
    education = np.random.choice(["Graduate", "Not Graduate"], size=n, p=[0.78, 0.22])
    self_employed = np.random.choice(["Yes", "No"], size=n, p=[0.14, 0.86])

    property_area = np.random.choice(["Urban", "Semiurban", "Rural"], size=n, p=[0.38, 0.38, 0.24])

    # Income: log-normal distribution to mimic real income skew
    applicant_income = np.round(np.random.lognormal(mean=8.4, sigma=0.45, size=n)).astype(int)
    applicant_income = np.clip(applicant_income, 1500, 40000)

    has_coapplicant = married == "Yes"
    coapplicant_income = np.where(
        has_coapplicant,
        np.round(np.random.lognormal(mean=7.6, sigma=0.6, size=n)).astype(int),
        0
    )
    coapplicant_income = np.clip(coapplicant_income, 0, 20000)

    total_income = applicant_income + coapplicant_income

    # Loan amount roughly proportional to income with noise
    loan_amount = np.round((total_income * np.random.uniform(0.08, 0.22, size=n))).astype(int)
    loan_amount = np.clip(loan_amount, 50, 700)

    loan_amount_term = np.random.choice(
        [120, 180, 240, 300, 360], size=n, p=[0.05, 0.1, 0.15, 0.2, 0.5]
    )

    # Credit history: 1 = good, 0 = bad. Most applicants have good credit.
    credit_history = np.random.choice([1, 0], size=n, p=[0.84, 0.16])

    # Introduce some missing values (realistic messiness)
    df = pd.DataFrame({
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
    })

    # --- Simulate the approval decision with a believable underlying logic ---
    # Credit history dominates; income, loan-to-income ratio, and education matter too.
    # loan_to_income is annual-income-relative loan burden, typically ranging ~2-18.
    loan_to_income = loan_amount * 1000 / (total_income * 12 + 1)
    loan_to_income_norm = (loan_to_income - loan_to_income.mean()) / loan_to_income.std()

    income_norm = (total_income - total_income.mean()) / total_income.std()

    score = (
        3.0 * credit_history
        - 0.9 * loan_to_income_norm
        + 0.35 * income_norm
        + 0.4 * (education == "Graduate").astype(int)
        + 0.25 * (married == "Yes").astype(int)
        - 0.15 * dependents
        + 0.2 * (property_area == "Semiurban").astype(int)
        - 0.2 * (self_employed == "Yes").astype(int)
        - 1.6  # intercept to center approval rate around realistic ~68%
        + np.random.normal(0, 0.7, size=n)  # noise
    )

    prob_approved = 1 / (1 + np.exp(-score))
    loan_status = np.where(prob_approved > 0.5, "Y", "N")
    df["Loan_Status"] = loan_status

    # Inject realistic missingness (~3-6% per column, like the real dataset)
    for col, frac in [("Gender", 0.02), ("Married", 0.005), ("Dependents", 0.025),
                       ("Self_Employed", 0.05), ("LoanAmount", 0.035),
                       ("Loan_Amount_Term", 0.02), ("Credit_History", 0.08)]:
        idx = np.random.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = np.nan

    # Add a simple Loan_ID column like the original Kaggle dataset
    df.insert(0, "Loan_ID", [f"LP{str(i).zfill(6)}" for i in range(1, n + 1)])

    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/loan_data.csv", index=False)
    print(f"Saved synthetic dataset with {len(df)} rows to data/loan_data.csv")
    print(df["Loan_Status"].value_counts(normalize=True))
