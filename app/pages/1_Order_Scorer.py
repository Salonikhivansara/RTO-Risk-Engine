
import sys
from pathlib import Path
from datetime import date, datetime

import streamlit as st
import pandas as pd
import joblib

# Project root
BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.rules import recommend_action

st.set_page_config(
    page_title="RTO Order Risk Scorer",
    page_icon="📦",
    layout="centered"
)

st.title("📦 RTO Order Risk Scorer")

st.write(
    "Enter order details to estimate the probability of an order "
    "being returned to origin (RTO)."
)

st.caption(
    "Predictions use a Logistic Regression model trained on "
    "synthetic e-commerce order data."
)

# Shared thresholds
HIGH_VALUE_THRESHOLD = 5000
HIGH_DISCOUNT_THRESHOLD = 25
POOR_ADDRESS_THRESHOLD = 3
DECISION_THRESHOLD = 0.21

# Load v3 model
MODEL_PATH = BASE_DIR / "models" / "rto_model.pkl"
model = joblib.load(MODEL_PATH)

# Exact feature order used during training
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

st.subheader("Order Details")

order_value = st.number_input(
    "Order Value (₹)",
    min_value=300,
    max_value=100000,
    value=2500,
    step=100
)

customer_past_orders = st.number_input(
    "Previous Customer Orders",
    min_value=0,
    max_value=100,
    value=0
)

address_quality_score = st.slider(
    "Address Quality Score",
    min_value=1,
    max_value=10,
    value=5
)

payment_method = st.selectbox(
    "Payment Method",
    ["COD", "Prepaid"]
)

discount_percent = st.slider(
    "Discount Percentage",
    min_value=0,
    max_value=100,
    value=10
)

order_date = st.date_input(
    "Order Date",
    value=date.today()
)

order_hour = st.slider(
    "Order Hour",
    min_value=0,
    max_value=23,
    value=datetime.now().hour
)

# Predict
if st.button("Predict RTO Risk", type="primary"):

    is_weekend = int(order_date.weekday() >= 5)

    is_night_order = int(
        order_hour <= 5 or order_hour >= 22
    )

    is_new_customer = int(
        customer_past_orders == 0
    )

    is_repeat_customer = int(
        customer_past_orders > 0
    )

    poor_address = int(
        address_quality_score <= POOR_ADDRESS_THRESHOLD
    )

    is_cod = int(
        payment_method == "COD"
    )

    high_value_order = int(
        order_value >= HIGH_VALUE_THRESHOLD
    )

    high_value_cod = int(
        high_value_order == 1 and is_cod == 1
    )

    high_discount = int(
        discount_percent >= HIGH_DISCOUNT_THRESHOLD
    )

    cod_new_customer = int(
        is_cod == 1 and is_new_customer == 1
    )

    cod_new_high_value = int(
        is_cod == 1
        and is_new_customer == 1
        and high_value_order == 1
    )

    features = {
        "order_value": order_value,
        "customer_past_orders": customer_past_orders,
        "address_quality_score": address_quality_score,
        "order_month": order_date.month,
        "order_day": order_date.day,
        "order_weekday": order_date.weekday(),
        "order_hour": order_hour,
        "is_weekend": is_weekend,
        "is_night_order": is_night_order,
        "is_new_customer": is_new_customer,
        "is_repeat_customer": is_repeat_customer,
        "poor_address": poor_address,
        "is_cod": is_cod,
        "high_value_order": high_value_order,
        "high_value_cod": high_value_cod,
        "high_discount": high_discount,
        "cod_new_customer": cod_new_customer,
        "cod_new_high_value": cod_new_high_value
    }

    new_order = pd.DataFrame(
        [features],
        columns=FEATURES
    )

    probability = float(
        model.predict_proba(new_order)[0][1]
    )

    action = recommend_action(
        probability,
        payment_method
    )

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Estimated RTO Risk",
        f"{probability * 100:.2f}%"
    )

    st.progress(probability)

    st.caption(
        f"Model decision threshold: {DECISION_THRESHOLD:.0%}"
    )

    st.subheader("Recommended Business Action")

    if action == "BLOCK_COD":
        st.error(action)
    elif action == "PUSH_PREPAID":
        st.warning(action)
    elif action == "WHATSAPP_CONFIRM":
        st.info(action)
    else:
        st.success(action)
