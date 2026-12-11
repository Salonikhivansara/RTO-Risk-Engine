
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

# Project root
BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

st.set_page_config(
    page_title="RTO Savings Simulator",
    page_icon="💰",
    layout="wide"
)

st.title("💰 RTO Savings Simulator")

st.write(
    "Estimate potential savings by preventing RTO orders "
    "among the highest-risk orders."
)

st.caption(
    "This is a historical backtest using synthetic data, "
    "not a guarantee of future savings."
)

# Business assumptions
COST_PER_RTO = 180
HIGH_RISK_PERCENTAGE = 0.10

# Prevention assumption
prevention_rate = st.slider(
    "Estimated RTO prevention rate (%)",
    min_value=0,
    max_value=100,
    value=50,
    step=5
)

# Load processed data
@st.cache_data
def load_data():
    data_path = BASE_DIR / "data" / "processed" / "rto_features.csv"

    data = pd.read_csv(data_path)
    data["order_date"] = pd.to_datetime(data["order_date"])

    return data.sort_values("order_date").reset_index(drop=True)


# Load calibrated model
@st.cache_resource
def load_model():
    model_path = BASE_DIR / "models" / "calibrated_rto_model.pkl"
    return joblib.load(model_path)


df = load_data()
model = load_model()

# Latest 20% chronological test period
split_index = int(len(df) * 0.80)
test_df = df.iloc[split_index:].copy()

# Same 16 features used during model training
features = [
    "order_value",
    "customer_past_orders",
    "address_quality_score",
    "order_month",
    "order_day",
    "order_weekday",
    "order_hour",
    "is_weekend",
    "is_night_order",
    "is_new_customer",
    "is_repeat_customer",
    "poor_address",
    "is_cod",
    "high_value_order",
    "high_value_cod",
    "high_discount"
]

# Predict RTO probability
test_df["predicted_rto_risk"] = model.predict_proba(
    test_df[features]
)[:, 1]

# Select top 10% highest-risk orders
high_risk_count = max(
    1,
    int(len(test_df) * HIGH_RISK_PERCENTAGE)
)

high_risk_orders = test_df.nlargest(
    high_risk_count,
    "predicted_rto_risk"
).copy()

# Historical RTO outcomes in the selected group
observed_rto_count = int(
    high_risk_orders["is_rto"].sum()
)

# Illustrative prevention estimate
prevented_rto_count = int(
    observed_rto_count * prevention_rate / 100
)

estimated_savings = prevented_rto_count * COST_PER_RTO

# Results
st.subheader("Simulation Results")

col1, col2 = st.columns(2)

col1.metric(
    "High-Risk Orders",
    f"{high_risk_count:,}"
)

col2.metric(
    "Observed RTO Orders",
    f"{observed_rto_count:,}"
)

col3, col4 = st.columns(2)

col3.metric(
    "Estimated Prevented RTOs",
    f"{prevented_rto_count:,}"
)

col4.metric(
    "Assumed Cost Per RTO",
    f"₹{COST_PER_RTO}"
)

st.divider()

st.subheader("Estimated Gross Savings")

st.title(f"₹{estimated_savings:,.0f}")

st.caption(
    f"Assumes a {prevention_rate}% prevention rate "
    "among observed RTO orders in the top 10% risk group. "
    "Uses ₹180 per RTO and excludes intervention costs "
    "and other indirect costs. Actual savings may differ."
)

# Risk group details
with st.expander("View high-risk orders"):
    st.dataframe(
        high_risk_orders[
            [
                "order_id",
                "order_value",
                "payment_method",
                "predicted_rto_risk",
                "is_rto"
            ]
        ].head(100),
        use_container_width=True
    )
