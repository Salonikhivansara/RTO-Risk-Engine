
import streamlit as st
import pandas as pd
import joblib

st.title("RTO Savings Simulator")

st.write(
    "Estimate potential savings by preventing high-risk RTO orders."
)

# Business assumptions
COST_PER_RTO = 180
HIGH_RISK_PERCENTAGE = 0.10

# Prevention rate selected by user
prevention_rate = st.slider(
    "Estimated RTO prevention rate (%)",
    min_value=0,
    max_value=100,
    value=50,
    step=5
)

# Load data and calibrated model
@st.cache_data
def load_data():
    data = pd.read_csv("data/processed/rto_features.csv")
    data["order_date"] = pd.to_datetime(data["order_date"])
    return data.sort_values("order_date").reset_index(drop=True)

@st.cache_resource
def load_model():
    return joblib.load("models/calibrated_rto_model.pkl")

df = load_data()
model = load_model()

# Select the latest 20% as the test period
split_index = int(len(df) * 0.80)
test_df = df.iloc[split_index:].copy()

# Features used during model training
features = [
    "order_value",
    "customer_past_orders",
    "address_quality_score",
    "order_month",
    "order_day",
    "order_weekday",
    "is_new_customer",
    "poor_address",
    "is_cod"
]

# Predict risk using the calibrated model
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
)

# Calculate estimated savings
observed_rto_count = int(
    high_risk_orders["is_rto"].sum()
)

prevented_rto_count = int(
    observed_rto_count * prevention_rate / 100
)

estimated_savings = prevented_rto_count * COST_PER_RTO

# Display results
st.subheader("Simulation Results")

col1, col2 = st.columns(2)

col1.metric("High-Risk Orders", f"{high_risk_count:,}")
col2.metric("Observed RTO Orders", f"{observed_rto_count:,}")

col3, col4 = st.columns(2)

col3.metric("Estimated Prevented RTOs", f"{prevented_rto_count:,}")
col4.metric("Cost Per RTO", f"₹{COST_PER_RTO}")

st.divider()

st.subheader("Estimated Business Savings")

st.title(f"₹{estimated_savings:,.0f}")

st.caption(
    f"Based on a {prevention_rate}% prevention assumption "
    "and observed RTO outcomes in the high-risk group. "
    "This is an illustrative estimate, not a guaranteed saving."
)

# Show high-risk order details
with st.expander("View high-risk orders"):
    st.dataframe(
        high_risk_orders[
            ["order_id", "order_value", "payment_method",
             "predicted_rto_risk", "is_rto"]
        ].head(100),
        use_container_width=True
    )
