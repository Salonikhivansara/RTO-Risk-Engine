
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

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
    "This is an illustrative holdout simulation using synthetic data. "
    "It does not guarantee future business savings."
)

# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

COST_PER_RTO = 180
HIGH_RISK_PERCENTAGE = 0.10

FEATURES = [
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
    "high_discount",
    "cod_new_customer",
    "cod_new_high_value"
]

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    data_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "rto_features.csv"
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {data_path}"
        )

    data = pd.read_csv(data_path)

    required_columns = FEATURES + [
        "order_date",
        "is_rto",
        "order_id",
        "payment_method"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    data["order_date"] = pd.to_datetime(
        data["order_date"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["order_date"]
    ).copy()

    return (
        data.sort_values("order_date")
        .reset_index(drop=True)
    )


# --------------------------------------------------
# LOAD V3 MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    model_path = BASE_DIR / "models" / "rto_model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"V3 model not found: {model_path}"
        )

    return joblib.load(model_path)


# --------------------------------------------------
# LOAD PROJECT FILES
# --------------------------------------------------

try:
    df = load_data()
    model = load_model()

except Exception as error:
    st.error(f"Unable to load simulation files: {error}")
    st.stop()


if len(df) < 10:
    st.error("Not enough records to run the simulation.")
    st.stop()


# --------------------------------------------------
# CHRONOLOGICAL HOLDOUT DATA
# --------------------------------------------------

split_index = int(len(df) * 0.80)

test_df = df.iloc[split_index:].copy()

if test_df.empty:
    st.error("The holdout test dataset is empty.")
    st.stop()


# --------------------------------------------------
# PREVENTION ASSUMPTION
# --------------------------------------------------

prevention_rate = st.slider(
    "Estimated RTO prevention rate (%)",
    min_value=0,
    max_value=100,
    value=50,
    step=5
)


# --------------------------------------------------
# PREDICT USING V3 MODEL
# --------------------------------------------------

try:
    test_df["predicted_rto_risk"] = (
        model.predict_proba(test_df[FEATURES])[:, 1]
    )

except Exception as error:
    st.error(f"Model prediction failed: {error}")
    st.stop()


# --------------------------------------------------
# SELECT TOP 10% HIGH-RISK ORDERS
# --------------------------------------------------

high_risk_count = max(
    1,
    int(len(test_df) * HIGH_RISK_PERCENTAGE)
)

high_risk_orders = test_df.nlargest(
    high_risk_count,
    "predicted_rto_risk"
).copy()


# --------------------------------------------------
# BUSINESS IMPACT CALCULATIONS
# --------------------------------------------------

observed_rto_count = int(
    high_risk_orders["is_rto"].sum()
)

# Round to nearest whole order, with .5 rounded upward.
prevented_rto_count = int(
    observed_rto_count * prevention_rate / 100 + 0.5
)

estimated_gross_savings = (
    prevented_rto_count * COST_PER_RTO
)

high_risk_rto_rate = (
    observed_rto_count / high_risk_count * 100
)

test_period_start = test_df["order_date"].min().date()
test_period_end = test_df["order_date"].max().date()


# --------------------------------------------------
# SIMULATION RESULTS
# --------------------------------------------------

st.subheader("Simulation Results")

st.caption(
    f"V3 Logistic Regression | "
    f"Top {HIGH_RISK_PERCENTAGE:.0%} risk group | "
    f"Holdout period: {test_period_start} to {test_period_end}"
)

col1, col2 = st.columns(2)

col1.metric(
    "Holdout Orders",
    f"{len(test_df):,}"
)

col2.metric(
    "High-Risk Orders",
    f"{high_risk_count:,}"
)

col3, col4 = st.columns(2)

col3.metric(
    "Observed RTO Orders in High-Risk Group",
    f"{observed_rto_count:,}"
)

col4.metric(
    "RTO Rate in High-Risk Group",
    f"{high_risk_rto_rate:.2f}%"
)

st.divider()


# --------------------------------------------------
# ESTIMATED BUSINESS IMPACT
# --------------------------------------------------

st.subheader("Estimated Business Impact")

col5, col6 = st.columns(2)

col5.metric(
    "Estimated Prevented RTOs",
    f"{prevented_rto_count:,}"
)

col6.metric(
    "Assumed Cost Per RTO",
    f"₹{COST_PER_RTO:,}"
)

st.subheader("Estimated Gross Savings")

st.title(
    f"₹{estimated_gross_savings:,.0f}"
)

st.caption(
    f"Calculation: {prevented_rto_count:,} estimated prevented RTOs "
    f"× ₹{COST_PER_RTO:,} assumed cost per RTO."
)

st.info(
    f"This scenario assumes a {prevention_rate}% prevention rate "
    f"among the {observed_rto_count:,} observed RTO orders in the "
    f"top 10% risk group. This is gross estimated savings only. "
    f"It excludes intervention costs, false-positive costs, and "
    f"other indirect costs. The prevention rate and ₹180 cost are "
    f"illustrative assumptions, not measured business outcomes."
)


# --------------------------------------------------
# HIGH-RISK ORDER DETAILS
# --------------------------------------------------

with st.expander("View high-risk orders"):

    display_df = high_risk_orders[
        [
            "order_id",
            "order_value",
            "payment_method",
            "predicted_rto_risk",
            "is_rto"
        ]
    ].head(100).copy()

    display_df["predicted_rto_risk"] = (
        display_df["predicted_rto_risk"] * 100
    ).round(2)

    display_df = display_df.rename(
        columns={
            "predicted_rto_risk":
                "predicted_rto_risk_percent"
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True
    )
