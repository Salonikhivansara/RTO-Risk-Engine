
# 📦 RTO Risk Engine
### E-commerce Return to Origin Risk Analytics

An end-to-end data analytics and machine learning project that analyzes e-commerce Return to Origin (RTO) orders and identifies potentially risky orders.

## 🎯 Project Objective

RTO occurs when an order is shipped but cannot be successfully delivered and returns to the seller.

This project aims to:
- Analyze RTO patterns in e-commerce orders.
- Identify factors associated with higher RTO rates.
- Predict RTO risk using machine learning.
- Recommend actions for high-risk COD orders.
- Estimate potential savings through an RTO savings simulator.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- SQLite and SQL
- Scikit-learn
- LightGBM
- SHAP
- Streamlit
- Matplotlib

## 📊 Dataset Overview

This project uses a synthetically generated dataset.

| Metric | Value |
|---|---:|
| Total Orders | 300,000 |
| RTO Orders | 94,641 |
| Delivered Orders | 205,359 |
| Overall RTO Rate | 31.55% |

The dataset covers 12 months, from December 2025 to November 2026.

## 🔍 Exploratory Data Analysis

Key findings:

- COD RTO rate: 40.06%
- Prepaid RTO rate: 15.69%
- New customer RTO rate: 45.77%
- Repeat customer RTO rate: 30.53%
- Poor address quality is associated with higher RTO.

## 🤖 Machine Learning Models

Two models were trained using a chronological train-test split.

| Model | Accuracy | RTO Precision | RTO Recall | RTO F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 69.79% | 54% | 33% | 0.41 |
| LightGBM | 69.65% | 53% | 32% | 0.40 |

A calibrated Logistic Regression model was also developed.

- Calibrated model accuracy: 69.79%
- Brier score: 0.1945
- RTO recall: 35%

## 📈 Model Explainability

SHAP was used to understand the factors influencing model predictions.

Generated reports:
- `reports/shap_summary.png`
- `reports/shap_importance.png`
- `reports/feature_importance.png`

## 💰 RTO Savings Simulator

The simulator identifies the top 10% of orders by predicted RTO risk.

Example test-period results:

- Test orders: 60,000
- High-risk orders: 6,000
- Observed RTOs in high-risk group: 3,265
- Assumed prevention rate: 30%
- Estimated prevented RTOs: 979
- Assumed cost per RTO: ₹180
- Estimated savings: ₹176,220

Savings are illustrative estimates based on an assumed prevention rate, not guaranteed business results.

## 📊 Streamlit Dashboard

The interactive dashboard includes:

1. Business Overview
2. Order Risk Scorer
3. Pincode RTO Analysis
4. RTO Savings Simulator
5. Courier Partner Comparison

## 🚀 How to Run the Project

### Step 1: Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Generate the dataset

```bash
python src/data_gen.py
```

### Step 4: Load data into SQLite

```bash
python src/load_db.py
```

### Step 5: Run the dashboard

```bash
python -m streamlit run app/Home.py
```

## 📁 Project Structure

```text
RTO_Risk_Engine/
│
├── app/
│   ├── Home.py
│   └── pages/
│
├── config/
├── data/
│   ├── raw/
│   ├── processed/
│   └── rto.db
│
├── docs/
├── models/
├── notebooks/
├── reports/
├── src/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 💡 Business Recommendations

- Encourage prepaid payments for high-risk COD orders.
- Confirm risky orders through WhatsApp.
- Improve address verification.
- Monitor new customer orders.
- Track pincode and courier performance.

## ⚠️ Project Limitations

- The dataset is synthetic, not real company data.
- Model performance is based on a chronological test set.
- Model predictions are not guaranteed delivery outcomes.
- Savings calculations use an assumed prevention rate.
- Courier and category differences are illustrative.

## 👩‍💻 Project Purpose

This project demonstrates practical skills in data analytics, SQL, Python, machine learning, model explainability, and dashboard development.

## Automated API Testing

The API is tested using Pytest and FastAPI TestClient.

### Install Testing Libraries

```bash
pip install pytest httpx
```

### Run Tests

```bash
python -m pytest tests/test_api.py -v
```

### Test Results

- Home endpoint: PASSED
- Health endpoint: PASSED
- RTO scoring endpoint: PASSED
- Invalid order validation: PASSED

Total: 4 tests passed.


## Project Architecture

```mermaid
flowchart TD
    A[Raw E-commerce Data] --> B[Data Cleaning]
    B --> C[Feature Engineering]
    C --> D[Machine Learning Model]
    D --> E[RTO Risk Prediction]
    E --> F[Business Rules]
    F --> G[Recommended Action]
    G --> H[Streamlit Dashboard]
    G --> I[FastAPI]
    I --> J[Docker Container]
```
