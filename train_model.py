"""
train_model.py
---------------
Trains and compares multiple classification models on the loan
approval dataset, selects the best performer, and saves the final
model pipeline (preprocessing params + encoders + scaler + model)
to disk for use by the Streamlit app.

Usage:
    python src/train_model.py
"""

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              f1_score, precision_score, recall_score,
                              roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preprocessing import (CATEGORICAL_COLS, FEATURE_ORDER, NUMERICAL_COLS,
                            build_preprocessed_frame)

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[info] xgboost not installed — skipping XGBoost model. "
          "Run `pip install xgboost` to include it.")

RANDOM_STATE = 42


def load_data(path="data/loan_data.csv"):
    df = pd.read_csv(path)
    df = df.drop(columns=["Loan_ID"])
    return df


def encode_categoricals(df, encoders=None):
    df = df.copy()
    fitted = {}
    for col in CATEGORICAL_COLS:
        if encoders is not None and col in encoders:
            le = encoders[col]
            df[col] = le.transform(df[col])
        else:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            fitted[col] = le
    if encoders is None:
        encoders = fitted
    return df, encoders


def main():
    print("=" * 60)
    print("Loan Approval Predictor — Model Training Pipeline")
    print("=" * 60)

    # 1. Load data
    df = load_data()
    print(f"\nLoaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # 2. Preprocess (impute + feature engineering)
    df_processed, medians, modes = build_preprocessed_frame(df)

    # 3. Encode target
    y = (df_processed["Loan_Status"] == "Y").astype(int)
    X = df_processed[FEATURE_ORDER]

    # 4. Encode categoricals
    X_encoded, encoders = encode_categoricals(X)

    # 5. Train/test split (80/20, stratified to preserve class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")

    # 6. Scale numerical features (helps Logistic Regression / consistency)
    scaler = StandardScaler()
    num_cols_full = NUMERICAL_COLS + ["Total_Income", "Loan_To_Income"]
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[num_cols_full] = scaler.fit_transform(X_train[num_cols_full])
    X_test_scaled[num_cols_full] = scaler.transform(X_test[num_cols_full])

    # 7. Define candidate models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8,
                                                  random_state=RANDOM_STATE),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.08,
            use_label_encoder=False, eval_metric="logloss", random_state=RANDOM_STATE
        )

    # 8. Train + evaluate each model
    results = {}
    trained_models = {}
    print("\n" + "-" * 60)
    print("Training & evaluating models...")
    print("-" * 60)

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        results[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
        }
        trained_models[name] = model

        print(f"\n{name}:")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall   : {rec:.4f}")
        print(f"  F1-Score : {f1:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")

    # 9. Hyperparameter tuning on the best baseline model (Random Forest)
    print("\n" + "-" * 60)
    print("Hyperparameter tuning: Random Forest (GridSearchCV)")
    print("-" * 60)

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 8, 12, None],
        "min_samples_split": [2, 5, 10],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        param_grid, cv=5, scoring="f1", n_jobs=-1
    )
    grid.fit(X_train_scaled, y_train)
    best_rf = grid.best_estimator_
    print(f"Best params: {grid.best_params_}")

    preds = best_rf.predict(X_test_scaled)
    probs = best_rf.predict_proba(X_test_scaled)[:, 1]
    tuned_results = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1_score": round(f1_score(y_test, preds), 4),
        "roc_auc": round(roc_auc_score(y_test, probs), 4),
    }
    results["Random Forest (Tuned)"] = tuned_results
    trained_models["Random Forest (Tuned)"] = best_rf
    print(f"Tuned Random Forest F1-Score: {tuned_results['f1_score']:.4f}")

    # 10. Select best model by F1-score
    best_name = max(results, key=lambda k: results[k]["f1_score"])
    best_model = trained_models[best_name]
    print("\n" + "=" * 60)
    print(f"BEST MODEL: {best_name}  (F1-Score: {results[best_name]['f1_score']:.4f})")
    print("=" * 60)

    print("\nClassification report for best model:")
    print(classification_report(y_test, best_model.predict(X_test_scaled),
                                  target_names=["Rejected", "Approved"]))

    # 11. Feature importance (if available)
    feature_importance = None
    if hasattr(best_model, "feature_importances_"):
        feature_importance = dict(zip(FEATURE_ORDER, best_model.feature_importances_.round(4).tolist()))
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: -x[1]))
        print("\nFeature importance:")
        for feat, imp in feature_importance.items():
            print(f"  {feat}: {imp:.4f}")
    elif hasattr(best_model, "coef_"):
        feature_importance = dict(zip(FEATURE_ORDER, np.abs(best_model.coef_[0]).round(4).tolist()))
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: -x[1]))

    # 12. Save everything needed for inference
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "scaler": scaler,
        "encoders": encoders,
        "medians": medians,
        "modes": modes,
        "feature_order": FEATURE_ORDER,
        "numerical_cols_to_scale": num_cols_full,
    }
    joblib.dump(artifact, "models/loan_model.pkl")
    print("\nSaved best model pipeline to models/loan_model.pkl")

    # 13. Save metrics + metadata as JSON (used by README / app display)
    metadata = {
        "best_model": best_name,
        "results": results,
        "feature_importance": feature_importance,
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
    }
    with open("models/metrics.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print("Saved metrics to models/metrics.json")


if __name__ == "__main__":
    main()
