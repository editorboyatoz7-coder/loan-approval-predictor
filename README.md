# 🏦 Loan Approval Predictor

A machine learning project that predicts whether a loan application will be **approved** or **rejected** based on applicant details such as income, credit history, education, and loan amount requested.

Built as an internship project demonstrating a complete, end-to-end ML pipeline — from data generation through preprocessing, model training/comparison, hyperparameter tuning, and deployment as an interactive web app.

> ⚠️ **Disclaimer:** This project uses a **synthetic (simulated) dataset** generated to mimic realistic loan-application patterns. It is built for educational/portfolio purposes only and should not be used for real lending decisions.

---

## 🔍 Demo

Run the app locally (see [Quick Start](#-quick-start)) to get an interface like this:

- Enter applicant details (income, credit history, loan amount, etc.)
- Get an instant **Approved / Rejected** prediction with confidence score
- View model comparison charts and feature importance

---

## 📂 Project Structure

```
loan-approval-predictor/
├── app/
│   └── streamlit_app.py       # Streamlit web application
├── src/
│   ├── generate_dataset.py    # Generates the synthetic dataset
│   ├── preprocessing.py       # Shared preprocessing/feature engineering
│   └── train_model.py         # Trains, compares, tunes, and saves the model
├── data/
│   └── loan_data.csv          # Generated dataset (created after running generate_dataset.py)
├── models/
│   ├── loan_model.pkl         # Saved trained model pipeline (created after training)
│   └── metrics.json           # Saved evaluation metrics (created after training)
├── notebooks/
│   └── EDA.ipynb              # Exploratory data analysis notebook
├── .streamlit/
│   └── config.toml            # Streamlit theme config
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/loan-approval-predictor.git
cd loan-approval-predictor
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate the dataset
```bash
python src/generate_dataset.py
```
This creates `data/loan_data.csv` (1200 synthetic applicant records).

### 5. Train the models
```bash
python src/train_model.py
```
This will:
- Preprocess the data (impute missing values, encode categoricals, engineer features)
- Train Logistic Regression, Decision Tree, Random Forest (and XGBoost if installed)
- Tune the best model with GridSearchCV
- Save the final pipeline to `models/loan_model.pkl`
- Save evaluation metrics to `models/metrics.json`

### 6. Run the web app
```bash
streamlit run app/streamlit_app.py
```
Then open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## 📊 Results

After running `train_model.py`, you'll see a comparison like:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | ~0.92 | ~0.94 | ~0.95 | ~0.95 |
| Decision Tree | ~0.88 | ~0.91 | ~0.94 | ~0.93 |
| Random Forest | ~0.93 | ~0.94 | ~0.97 | ~0.96 |
| **Random Forest (Tuned)** | **~0.94** | **~0.95** | **~0.97** | **~0.96** |

*(Exact numbers will vary slightly by environment/random seed; see `models/metrics.json` after training for your actual run.)*

**Top predictive features:** `Credit_History`, `Loan_To_Income` ratio, and `Total_Income` — consistent with how real-world lending decisions are typically made.

---

## 🧠 Methodology

1. **Data Generation** — Synthetic dataset of 1,200 applicants with realistic income distributions, missing values, and an approval-probability function driven primarily by credit history, loan-to-income ratio, and income.
2. **Preprocessing** — Median/mode imputation for missing values, Label Encoding for categorical features.
3. **Feature Engineering** — `Total_Income` (applicant + co-applicant income) and `Loan_To_Income` ratio.
4. **Model Training** — Compared Logistic Regression, Decision Tree, Random Forest, and XGBoost (if installed).
5. **Hyperparameter Tuning** — GridSearchCV (5-fold CV) on Random Forest across `n_estimators`, `max_depth`, `min_samples_split`.
6. **Evaluation** — Accuracy, Precision, Recall, F1-Score, ROC-AUC on a held-out 20% test set.
7. **Deployment** — Streamlit app with a prediction form, model insights dashboard, and project info page.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.9+ |
| Data Handling | pandas, numpy |
| Modeling | scikit-learn, xgboost |
| Visualization | plotly, matplotlib, seaborn |
| Deployment | Streamlit |
| Persistence | joblib |

---

## 🚀 Deploying to Streamlit Community Cloud (Free)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select this repo, and set the main file path to `app/streamlit_app.py`.
4. **Important:** Since `data/loan_data.csv` and `models/loan_model.pkl` are generated locally, either:
   - Run `generate_dataset.py` and `train_model.py` locally and commit the resulting `data/loan_data.csv` and `models/` files to the repo, **or**
   - Add a small startup check in the app to auto-generate/train if missing (see note below).
5. Click **Deploy**. Your app will be live at a public `*.streamlit.app` URL.

> 💡 The simplest path for grading/demo purposes: run steps 4–6 of Quick Start locally once, then `git add data/ models/` before pushing, so the deployed app has the trained model ready to go.

---

## 🔮 Future Improvements

- Add SHAP/LIME explainability directly in the app
- Add a fairness/bias audit module across protected attributes
- Support CSV batch predictions
- Add user authentication for a more production-like demo
- Swap in a real-world dataset (e.g., Kaggle Loan Prediction Dataset) for comparison

---

## 📄 License

This project is open-sourced for educational use. Feel free to fork and adapt for your own internship/learning projects.

---

## 🙋 Author

Prepared as part of an internship project submission.
