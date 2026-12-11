# 📦 RTO Risk Engine

### E-commerce Return-to-Origin (RTO) Risk Analytics

An end-to-end data analytics and machine learning project that estimates the Return-to-Origin (RTO) risk of e-commerce orders and recommends actions to help businesses manage potential RTO losses.

**Live Dashboard:** https://rto-risk-engine-qtpmqutkmqyvzx6bw9nkuk.streamlit.app/

**Live API:** https://rto-risk-engine-api.onrender.com

**API Documentation:** https://rto-risk-engine-api.onrender.com/docs

> Note: The deployed links may still run an earlier version until the latest local changes are deployed.

---

## 🎯 Business Problem

Cash on Delivery (COD) orders can result in Return-to-Origin when customers refuse or fail to accept deliveries.

RTO creates additional costs for e-commerce businesses, including forward shipping, reverse shipping, packaging, and COD fees.

This project demonstrates how data analytics and machine learning can help identify potentially risky orders before dispatch and recommend suitable business actions.

## 💡 Project Objectives

- Predict the probability of RTO for individual orders.
- Identify high-risk orders using customer and order information.
- Recommend actions such as `SHIP`, `WHATSAPP_CONFIRM`, `PUSH_PREPAID`, and `BLOCK_COD`.
- Analyze RTO patterns across pincodes and courier partners.
- Estimate potential savings through an RTO savings simulator.
- Provide predictions through a FastAPI service.

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Database | SQLite |
| Machine Learning | Scikit-learn, LightGBM |
| Model Explainability | SHAP |
| Dashboard | Streamlit |
| API | FastAPI |
| Deployment | Docker, Render, Streamlit Community Cloud |
| Testing | Pytest |
| Version Control | Git, GitHub |

## 📊 Dataset

This project uses a synthetically generated dataset containing **300,000 e-commerce orders**.

| Metric | Result |
|---|---:|
| Total Orders | 300,000 |
| RTO Orders | 82,036 |
| Delivered Orders | 217,964 |
| Overall RTO Rate | 27.35% |
| COD RTO Rate | 33.91% |
| Prepaid RTO Rate | 15.05% |
| Unique Customers | 49,874 |

The dataset contains order, customer, payment, courier, product category, pincode, and address-quality information.

The data is synthetic and does not represent actual customer or business transactions.

## 🎬 Project Demo

![RTO Risk Engine Demo](RTO_Risk_Engine_Demo.gif)

## ⚙️ Project Features

### 1. Business Overview Dashboard

Displays:
- Total orders
- RTO orders
- Delivered orders
- Overall RTO rate
- RTO rate by payment method
- RTO rate by customer type
- RTO rate by product category

### 2. Order Risk Scorer

Accepts order information and estimates the probability of RTO.

It also recommends a business action based on the predicted risk and payment method.

### 3. Pincode RTO Analysis

- Compares RTO rates across pincodes.
- Highlights the highest-risk and lowest-risk pincodes.
- Displays the top 10 high-risk pincodes.
- Provides a complete pincode performance table.

### 4. RTO Savings Simulator

Estimates potential gross savings by simulating RTO prevention among high-risk orders.

Users can adjust the assumed prevention rate and explore different business scenarios.

### 5. Courier Partner Comparison

Compares courier partners using:
- Total orders
- RTO orders
- RTO rate
- Delivery rate

### 6. Prediction API

A FastAPI service provides an endpoint to score individual orders.

## 🧠 Machine Learning

The project explores multiple classification approaches:

- Logistic Regression
- LightGBM
- Calibrated Logistic Regression

Feature engineering includes:
- Order value and order timing
- Customer order history
- Address quality
- COD and prepaid indicators
- High-value order indicators
- Discount-related features

A chronological data split is used to reduce the risk of training on future records when evaluating earlier predictions.

### Model Comparison

Logistic Regression and LightGBM were evaluated on a chronological 80/20 split.

| Metric | Logistic Regression | LightGBM |
|---|---:|---:|
| Accuracy | 61.79% | 63.04% |
| RTO Precision | 35.70% | 36.14% |
| RTO Recall | 62.04% | 58.38% |
| RTO F1 Score | 0.4532 | 0.4464 |
| PR-AUC | 0.3896 | 0.3861 |
| Brier Score | 0.2192 | 0.2191 |
| Top-Decile Lift | 1.83x | 1.78x |

### Calibrated Model Evaluation

The calibrated Logistic Regression model was evaluated separately using a chronological 70/10/20 split:

- Training records: 210,000
- Validation records: 30,000
- Final test records: 60,000
- Selected decision threshold: 0.22
- Accuracy: 49.29%
- RTO Precision: 31.54%
- RTO Recall: 84.30%
- RTO F1 Score: 0.4591
- PR-AUC: 0.3904
- Brier Score: 0.1775

The threshold was selected using validation F1 score.

The calibrated model prioritizes recall, meaning it identifies a large proportion of RTO orders but also produces false positives. Business action thresholds are illustrative and have not been optimized against real intervention costs or profits.

The model comparison and calibrated model results use different data splits, so they should not be interpreted as a direct like-for-like comparison.

All model results are based on synthetic data and do not guarantee real-world performance.

## 🚀 API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API home |
| GET | `/health` | Health check |
| POST | `/score` | Predict order RTO risk |

Example prediction response:

```json
{
  "rto_risk_percent": 49.39,
  "recommended_action": "PUSH_PREPAID"
}
```

The actual API response may include additional fields such as the decision threshold and payment method.

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[Synthetic Order Data] --> B[Data Processing]
    B --> C[Feature Engineering]
    C --> D[SQLite Database]
    C --> E[Machine Learning Models]
    E --> F[Calibrated Model]
    F --> G[FastAPI Prediction API]
    F --> H[Streamlit Dashboard]
    G --> I[Docker]
    I --> J[Render Deployment]
    H --> K[Streamlit Cloud]
```

## 💰 Business Impact Simulation

The simulator uses an illustrative cost-per-RTO assumption of ₹180:

| Cost Component | Assumption |
|---|---:|
| Forward Shipping | ₹70 |
| Reverse Shipping | ₹60 |
| Packaging | ₹20 |
| COD Fee | ₹30 |
| **Total** | **₹180** |

Estimated gross savings depend on:
- Number of high-risk orders
- Observed RTO orders among those orders
- Assumed prevention rate
- Assumed cost per RTO

These are historical scenario estimates using synthetic data. They are not guaranteed savings and exclude intervention costs and other indirect costs.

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
├── reports/
├── src/
│
├── tests/
│   └── test_api.py
│
├── Dockerfile
├── requirements.txt
└── README.md
```

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/Salonikhivansara/RTO-Risk-Engine.git
cd RTO-Risk-Engine
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit dashboard:

```bash
streamlit run app/Home.py
```

## 🐳 Run API Using Docker

Build the Docker image:

```bash
docker build -t rto-risk-engine .
```

Run the API container:

```bash
docker run -d -p 8000:8000 --name rto-api rto-risk-engine
```

Open the API documentation:

http://localhost:8000/docs

## 🧪 Testing

API tests are available in the `tests/` directory.

Run:

```bash
python -m pytest tests/test_api.py -v
```

## ⚠️ Limitations

- The dataset is synthetic, not real-world transaction data.
- Model predictions are estimates, not guaranteed outcomes.
- The calibrated model has relatively low precision and can generate false positives.
- Courier comparisons are exploratory and do not establish causal performance differences.
- Savings estimates depend on configurable business assumptions.
- Real-world deployment would require validation on actual business data and monitoring over time.

## 👩‍💻 Author

**Saloni Shetiya**

Data Analytics | Python | SQL | Machine Learning | Power BI

GitHub: https://github.com/Salonikhivansara