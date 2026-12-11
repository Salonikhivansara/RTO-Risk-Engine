# 📦 RTO Risk Engine

### E-commerce Return-to-Origin (RTO) Risk Analytics

An end-to-end data analytics and machine learning project that predicts potential e-commerce Return-to-Origin (RTO) risk, recommends business actions, and estimates possible savings from RTO prevention.

The project combines Python, SQL, machine learning, Streamlit, FastAPI, and business analytics in one portfolio application.

> **Current development version:** V3 - Logistic Regression with 18 engineered features.
> **Deployment status:** The public hosted links below still run the earlier V2 version. V3 is currently under local development and has not been deployed.

**Existing V2 Dashboard:** https://rto-risk-engine-qtpmqutkmqyvzx6bw9nkuk.streamlit.app/

**Existing V2 API:** https://rto-risk-engine-api.onrender.com

**Existing V2 API Documentation:** https://rto-risk-engine-api.onrender.com/docs

---

## 🎯 Business Problem

Cash on Delivery (COD) orders can result in Return-to-Origin when customers refuse or fail to accept deliveries.

RTO creates additional costs for e-commerce businesses, including:

- Forward shipping
- Reverse shipping
- Packaging
- COD-related fees

This project demonstrates how analytics and machine learning can help identify potentially risky orders before dispatch and recommend appropriate business actions.

## 💡 Project Objectives

- Predict the probability of RTO for individual orders.
- Identify potentially high-risk orders.
- Recommend suitable order-management actions.
- Analyze RTO patterns across pincodes.
- Compare courier partners using RTO performance.
- Simulate potential gross savings from RTO prevention.
- Provide predictions through a REST API.

## 🛠️ Technology Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Database | SQLite |
| Machine Learning | Scikit-learn |
| Model | Logistic Regression |
| Visualization | Matplotlib, Streamlit |
| API | FastAPI |
| API Testing | Pytest |
| Deployment Experiments | Docker, Render, Streamlit Community Cloud |
| Version Control | Git, GitHub |

## 📊 Dataset Overview

V3 uses a synthetically generated dataset containing **300,000 e-commerce orders**.

| Metric | Result |
|---|---:|
| Total Orders | 300,000 |
| RTO Orders | 60,366 |
| Non-RTO Orders | 239,634 |
| Overall RTO Rate | 20.12% |
| COD Orders | 65% |
| Prepaid Orders | 35% |
| Unique Customers | 83,633 |
| Courier Partners | 8 |
| Pincodes | 36 |

The generated dataset covers December 2025 to November 2026.

It includes order value, customer history, payment method, discount, courier partner, product category, pincode, and address-quality information.

**Important:** All records are synthetic. They do not represent actual customer transactions or measured business performance.

## ⚙️ Project Features

### 1. Business Overview Dashboard

Displays:

- Total orders and RTO orders
- Non-RTO orders
- Overall RTO rate
- RTO rate by payment method
- RTO rate by customer type
- RTO rate by product category

### 2. Order Risk Scorer

Accepts individual order details and predicts RTO risk.

Inputs include:

- Order value
- Previous customer orders
- Address quality
- Payment method
- Discount percentage
- Order date
- Order hour

The model uses 18 engineered features and recommends a business action.

### 3. Pincode RTO Analysis

- Compares RTO rates across pincodes.
- Identifies the highest-risk and lowest-risk pincodes.
- Displays the top 10 high-risk pincodes.
- Provides pincode-level performance analysis.

### 4. RTO Savings Simulator

Simulates potential gross savings by targeting the highest-risk 10% of orders.

Users can adjust the assumed prevention rate to explore different scenarios.

The simulator uses an illustrative cost of ₹180 per RTO and excludes intervention costs, false-positive costs, and indirect costs.

### 5. Courier Partner Comparison

Compares eight courier partners using:

- Total orders
- RTO orders
- RTO rate
- Non-RTO rate

Non-RTO orders are treated as delivered for this synthetic dataset.

### 6. Prediction API

A FastAPI application provides:

- `GET /` – API home
- `GET /health` – Model health check
- `POST /score` – Predict RTO risk and recommend an action

Interactive API documentation is available at `/docs`.

## 🧠 Machine Learning

### Model Approach

V3 uses Logistic Regression with a StandardScaler preprocessing pipeline.

The model was trained using 18 features:

1. order_value
2. customer_past_orders
3. address_quality_score
4. order_month
5. order_day
6. order_weekday
7. order_hour
8. is_weekend
9. is_night_order
10. is_new_customer
11. is_repeat_customer
12. poor_address
13. is_cod
14. high_value_order
15. high_value_cod
16. high_discount
17. cod_new_customer
18. cod_new_high_value

### Training Strategy

A chronological 70/10/20 split was used:

| Dataset | Orders |
|---|---:|
| Training | 210,000 |
| Validation | 30,000 |
| Final Testing | 60,000 |

The classification threshold was selected using validation-set F1 score.

**Selected threshold: 0.21**

The final test set was kept separate from threshold selection.

### Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 62.97% |
| RTO Precision | 31.50% |
| RTO Recall | 71.60% |
| F1 Score | 0.4375 |
| PR-AUC | 0.3881 |
| Brier Score | 0.1435 |
| Top-Decile RTO Rate | 46.75% |
| Top-Decile Lift | 2.32x |
| Top-Decile RTO Capture | 23.24% |

### Model Interpretation

The highest-risk 10% of test orders had an observed RTO rate of 46.75%, compared with an overall test-set RTO rate of approximately 20.11%.

This represents approximately 2.32 times the overall RTO rate.

The model prioritizes identifying potentially risky orders, but its precision is relatively low. Therefore, some orders flagged as high-risk would not actually become RTO orders.

The model is **not probability-calibrated**. Its predicted probabilities should be treated as model scores rather than guaranteed real-world probabilities.

All evaluation results are based on synthetic data.

## 🚦 Business Action Rules

The application uses shared business rules in `src/rules.py`.

| Predicted RTO Risk | COD Action |
|---|---|
| Below 22% | SHIP |
| 22% to below 40% | WHATSAPP_CONFIRM |
| 40% to below 60% | PUSH_PREPAID |
| 60% and above | BLOCK_COD |

For prepaid orders:

- Below 60%: SHIP
- 60% and above: WHATSAPP_CONFIRM

The model classification threshold (21%) is separate from the business-action thresholds (22%, 40%, and 60%).

These action thresholds are illustrative business rules, not thresholds optimized using real intervention costs or profits.

## 🔌 API Usage

### Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API home |
| GET | `/health` | Health check |
| POST | `/score` | Predict order RTO risk |

### Example Request

```json
{
  "order_value": 6500,
  "customer_past_orders": 0,
  "address_quality_score": 3,
  "order_month": 12,
  "order_day": 11,
  "order_weekday": 4,
  "order_hour": 21,
  "discount_percent": 30,
  "payment_method": "COD"
}
```

### Example Response

```json
{
  "rto_risk_percent": 71.08,
  "decision_threshold_percent": 21,
  "recommended_action": "BLOCK_COD",
  "payment_method": "COD"
}
```

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[Synthetic Order Data] --> B[Data Cleaning]
    B --> C[Feature Engineering]
    C --> D[SQLite Database]
    C --> E[Chronological Data Split]
    E --> F[Logistic Regression Model]
    F --> G[Model Evaluation]
    F --> H[Streamlit Dashboard]
    F --> I[FastAPI Prediction Service]
    J[Shared Business Rules] --> H
    J --> I
```

## 💰 Business Impact Simulation

The simulator uses the following illustrative cost assumptions:

| Cost Component | Assumed Cost |
|---|---:|
| Forward Shipping | ₹70 |
| Reverse Shipping | ₹60 |
| Packaging | ₹20 |
| COD Fee | ₹30 |
| **Total Cost per RTO** | **₹180** |

Example scenario:

| Metric | Result |
|---|---:|
| High-risk orders | 6,000 |
| Observed RTOs in high-risk group | 2,805 |
| Assumed prevention rate | 50% |
| Estimated prevented RTOs | 1,403 |
| Estimated gross savings | ₹252,540 |

These are illustrative estimates using synthetic data and configurable assumptions. They are not guaranteed savings or measured intervention outcomes.

## 📁 Project Structure

```text
RTO_Risk_Engine/
│
├── api/
│   └── main.py
│
├── app/
│   ├── Home.py
│   └── pages/
│       ├── 1_Order_Scorer.py
│       ├── 2_Pincode_Heatmap.py
│       ├── 3_Simulator.py
│       └── 4_Courier_Comparison.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── rto.db
│
├── models/
│   └── rto_model.pkl
│
├── reports/
│   └── model_evaluation.json
│
├── src/
│   ├── data_gen.py
│   ├── features.py
│   ├── train.py
│   └── rules.py
│
├── tests/
│   └── test_api.py
│
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Salonikhivansara/RTO-Risk-Engine.git
cd RTO-Risk-Engine
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the dataset

```bash
python src/data_gen.py
```

### 5. Generate features

```bash
python src/features.py
```

### 6. Train the model

```bash
python src/train.py
```

### 7. Run the Streamlit dashboard

```bash
streamlit run app/Home.py
```

### 8. Run the FastAPI service

```bash
uvicorn api.main:app --reload --port 8001
```

Open the API documentation:

```text
http://127.0.0.1:8001/docs
```

## 🧪 Testing

Automated API tests are available in the `tests/` directory.

Run:

```bash
python -m pytest -v
```

The current development version has passed:

- 7 automated API tests
- 5 direct business-rule boundary tests

## ⚠️ Limitations

- The dataset is synthetic and does not represent actual business transactions.
- Model performance on synthetic data may not generalize to real e-commerce orders.
- Model precision is relatively low, so false-positive predictions are expected.
- The model is not probability-calibrated.
- Business action thresholds are illustrative.
- Courier comparisons do not establish real-world courier performance or causality.
- Savings estimates depend on assumed prevention rates and costs.
- The simulator does not include intervention costs, false-positive costs, or indirect costs.
- Real-world deployment would require historical business data, external validation, monitoring, and testing of intervention outcomes.

## 👩‍💻 Project Purpose

This project was developed as a data analytics and machine learning portfolio project to demonstrate:

- Data generation and preprocessing
- Exploratory data analysis
- Feature engineering
- Classification model development
- Model evaluation
- Business analytics and visualization
- REST API development
- Automated testing
- End-to-end project development

---

**RTO Risk Engine | Data Analytics & Machine Learning Portfolio Project**
