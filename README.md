# Fraud Detection Prediction App

A machine learning project that flags potentially fraudulent financial transactions. It covers exploratory data analysis, a scikit-learn pipeline and an interactive Streamlit app that scores one transaction at a time.

> **Status:** learning and portfolio project. The model catches most fraud but raises many false alarms (see [Results](#results)), so it is not ready for real transaction decisions.

## Contents

- [Overview](#overview)
- [Project structure](#project-structure)
- [Dataset](#dataset)
- [Getting started](#getting-started)
- [Using the app](#using-the-app)
- [How the model works](#how-the-model-works)
- [Results](#results)
- [Key findings from the data](#key-findings-from-the-data)
- [Limitations and next steps](#limitations-and-next-steps)

## Overview

Fraud is rare in this data: 8,213 of 6,362,620 transactions, or about 0.13%. A model that always answered "not fraud" would be about 99.87% accurate and catch nothing. This project therefore uses class weighting and judges the model mainly on precision and recall for the fraud class.

**Tools:** Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, joblib, Streamlit

## Project structure

```
.
├── Fraud_detection.py            # Streamlit app
├── analytic_model.ipynb          # EDA, training and evaluation
├── fraud_detection_pipeline.pkl  # Saved preprocessing + model pipeline
├── requirements.txt              # App dependencies
├── .gitignore
└── AIML Dataset.csv              # Raw data (not committed to Git)
```

## Dataset

The data has 6,362,620 rows, 11 columns and no missing values. The CSV is excluded from Git because of its size. To retrain, place it in the project root and name it exactly `AIML Dataset.csv` (with a space).

| Column | Description |
|---|---|
| `step` | Time step of the transaction |
| `type` | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT` or `TRANSFER` |
| `amount` | Transaction amount |
| `nameOrig`, `nameDest` | Sender and receiver IDs |
| `oldbalanceOrg`, `newbalanceOrig` | Sender balance before and after |
| `oldbalanceDest`, `newbalanceDest` | Receiver balance before and after |
| `isFraud` | Target: 1 = fraud, 0 = legitimate |
| `isFlaggedFraud` | Flag already present in the data (16 rows) |

## Getting started

The pinned dependencies install, and the saved model loads, on Python 3.12.

```bash
# 1. Clone the repository
git clone <your-repository-url>
cd <your-repository-folder>

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate         # Windows

# 3. Install the app dependencies
pip install -r requirements.txt

# 4. Start the app
streamlit run Fraud_detection.py
```

The app opens at `http://localhost:8501` by default. You don't need the dataset to run it, because the trained pipeline is included.

To run the notebook as well, install its extra packages:

```bash
pip install numpy matplotlib seaborn jupyter
jupyter notebook analytic_model.ipynb
```

Running the whole notebook overwrites `fraud_detection_pipeline.pkl`.

## Using the app

1. Choose a transaction type.
2. Enter the amount and the sender's and receiver's balances before and after.
3. Click **Predict**.

The app shows the predicted class (`1` = fraud, `0` = not fraud), the model's fraud probability and a short message.

| Type | Amount | Sender old → new | Receiver old → new | Result |
|---|---|---|---|---|
| `CASH_OUT` | 1,000 | 10,000 → 9,000 | 0 → 0 | Not fraud (40.49%) |
| `TRANSFER` | 181 | 181 → 0 | 0 → 0 | Fraud (76.27%) |

The percentage is a model score, not a calibrated real-world probability, because the classes were reweighted during training.

## How the model works

```python
# Scale numeric columns and one-hot encode the transaction type.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="first"), categorical),
    ],
    remainder="drop",  # any column not listed above is ignored
)

# Keeping preprocessing and model together means the app applies
# exactly the same transformations that were used in training.
pipeline = Pipeline([
    ("prep", preprocessor),
    # "balanced" gives the rare fraud class much more weight.
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])
```

- **Features used:** `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`.
- **Split:** 70% training, 30% test, stratified on `isFraud`.
- **Excluded:** `step`, `nameOrig`, `nameDest` and `isFlaggedFraud`.
- **Note:** `balanceDiffOrig` and `balanceDiffDest` are calculated in the notebook and app, but the current model **does not use them**. They are not in the `numeric` list, so `remainder="drop"` removes them.

## Results

Test set of 1,908,786 transactions:

| Metric (fraud class) | Value |
|---|---|
| Recall | 94% |
| Precision | 2% |
| F1-score | 0.04 |
| Overall accuracy | 94.66% |

| | Predicted legitimate | Predicted fraud |
|---|---|---|
| **Actual legitimate** | 1,804,609 | 101,713 |
| **Actual fraud** | 150 | 2,314 |

The model caught 2,314 of 2,464 fraud cases. It also raised 101,713 false alarms, about 44 for every fraud caught. In a real review queue, that workload would matter as much as the recall.

The train/test split has no `random_state`, so retraining gives slightly different numbers.

## Key findings from the data

- The notebook compares fraud rates by transaction type and then focuses on `TRANSFER` and `CASH_OUT`.
- Individual numeric features have weak linear correlation with fraud (the largest is `amount`, about 0.08).
- Sender and receiver balances before and after are very highly correlated with each other.
- 1,188,074 `TRANSFER` or `CASH_OUT` transactions emptied a sender account that had a positive balance. This pattern alone does not prove fraud.

## Limitations and next steps

- [ ] Add the balance-difference features to `numeric`, retrain and compare.
- [ ] Set `random_state` for reproducible results.
- [ ] Try tree-based models such as Random Forest or gradient boosting.
- [ ] Tune the decision threshold using a validation set and the precision-recall curve.
- [ ] Report PR-AUC and use cross-validation.
- [ ] Test on later time periods using `step`, to mimic predicting future transactions.
- [ ] Check which balance values are actually known *before* a transaction is approved, to avoid data leakage.
- [ ] Add the notebook dependencies to a separate requirements file.

## Security note

The model is stored as a pickle-based file. Loading such a file can run code, so only load `.pkl` files from sources you trust. Keep the scikit-learn version matched to the one used to save the model.
