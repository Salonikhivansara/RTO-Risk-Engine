# 📦 RTO Risk Engine
### E-commerce Return-to-Origin (RTO) Risk Analytics

An end-to-end data analytics and machine learning project that predicts the Return-to-Origin (RTO) risk of e-commerce orders and recommends actions to reduce potential business losses.

**Live Dashboard:** https://rto-risk-engine-qtpmqutkmqyvzx6bw9nkuk.streamlit.app/

**Live API:** https://rto-risk-engine-api.onrender.com

**API Documentation:** https://rto-risk-engine-api.onrender.com/docs

---

## 🎯 Business Problem

Cash on Delivery (COD) orders can result in Return-to-Origin when customers refuse or fail to accept deliveries.

RTO creates additional costs for e-commerce businesses, including forward shipping, reverse shipping, packaging, and COD fees.

This project helps identify potentially risky orders before dispatch and recommends suitable business actions.

## 💡 Project Objectives

- Predict RTO probability for individual orders.
- Identify high-risk orders using customer and order information.
- Recommend actions such as PUSH PREPAID or BLOCK COD.
- Analyze RTO patterns across pincodes and courier partners.
- Estimate potential savings through an RTO savings simulator.

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Database | SQLite |
| Machine Learning | Scikit-learn, LightGBM |
| Explainability | SHAP |
| Dashboard | Streamlit |
| API | FastAPI |
| Deployment | Docker, Render, Streamlit Community Cloud |
| Version Control | Git, GitHub |

## 📊 Dataset

This project uses a **synthetically generated dataset** containing 300,000 e-commerce orders.

- Total orders: 300,000
- RTO orders: 94,641
- Delivered orders: 205,359
- Overall RTO rate: 31.55%
- Data period: December 2025 – November 2026

The dataset is synthetic and does not represent actual customer or business transactions.

## Project Demo

![RTO Risk Engine Demo](RTO_Risk_Engine_Demo.gif)

## ⚙️ Project Features

### 1. Business Overview Dashboard
Displays total orders, RTO orders, delivered orders, and overall RTO rate.

### 2. Order Risk Scorer
Accepts order information and predicts RTO risk with a recommended business action.

### 3. Pincode Heatmap
Analyzes RTO patterns across delivery pincodes.

### 4. Savings Simulator
Estimates potential savings from preventing high-risk RTO orders using configurable assumptions.

### 5. Courier Comparison
Compares RTO rates across courier partners.

### 6. Prediction API
A FastAPI service provides an endpoint to score individual orders.

## 🧠 Machine Learning

Models explored:
- Logistic Regression
- LightGBM
- Calibrated Logistic Regression

A chronological train-test split was used to evaluate model performance.

The calibrated model is used by the prediction API.
### Logistic Regression Evaluation

Evaluated on 60,000 test orders using a chronological train-test split.

- Accuracy: 69.79%
- PR-AUC: 0.4756
- RTO Precision: 54%
- RTO Recall: 33%
- Overall Test RTO Rate: 31.58%
- Top 10% Risky Orders RTO Rate: 54.42%
- Top-Decile Lift: 1.72x

The highest-risk 10% of orders had an observed RTO rate 1.72 times the overall test-set rate. These results are based on synthetic data and do not represent guaranteed real-world performance.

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
  "recommended_action": "PUSH PREPAID"
}
```

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[Synthetic Order Data] --> B[Data Processing]
    B --> C[SQLite Database]
    C --> D[Feature Engineering]
    D --> E[Machine Learning Model]
    E --> F[Calibrated Model]
    F --> G[FastAPI Prediction API]
    F --> H[Streamlit Dashboard]
    G --> I[Docker]
    I --> J[Render Deployment]
    H --> K[Streamlit Cloud]
```

## 💰 Business Impact Simulation

The savings simulator uses an illustrative cost-per-RTO assumption of ₹180.

This includes:
- Forward shipping: ₹70
- Reverse shipping: ₹60
- Packaging: ₹20
- COD fee: ₹30

Potential savings depend on the assumed RTO prevention rate. These are scenario estimates, not guaranteed business savings.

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

Run the API:

```bash
docker run -d -p 8000:8000 --name rto-api rto-risk-engine
```

Open the API documentation:

```text
http://localhost:8000/docs
```

## 🧪 Testing

API tests are available in the `tests/` directory.

Run tests:

```bash
python -m pytest tests/test_api.py -v
```

## ⚠️ Limitations

- The dataset is synthetic, not real-world transaction data.
- Model predictions are estimates and should not be treated as guaranteed outcomes.
- Courier comparisons are exploratory and do not establish causal courier performance differences.
- Savings estimates depend on configurable business assumptions.

## 👩‍💻 Author

**Saloni Shetiya**

Data Analytics | Python | SQL | Machine Learning | Power BI

GitHub: https://github.com/Salonikhivansara
