import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import streamlit as st
import pandas as pd
import joblib
from datetime import date

from src.rules import recommend_action

st.title("🎯 RTO Order Risk Scorer")

st.write("Enter order details to predict RTO risk.")

# Load trained model
model = joblib.load("models/rto_model.pkl")

# Order details
order_value = st.number_input(
    "Order Value (₹)", min_value=300, max_value=100000, value=2500
)

customer_past_orders = st.number_input(
    "Previous Customer Orders", min_value=0, max_value=100, value=0
)

address_quality_score = st.slider(
    "Address Quality Score", 1, 10, 5
)

payment_method = st.selectbox(
    "Payment Method", ["COD", "Prepaid"]
)

order_date = st.date_input("Order Date", value=date.today())

# Predict button
if st.button("Predict RTO Risk"):

    is_new_customer = int(customer_past_orders == 0)
    poor_address = int(address_quality_score <= 3)
    is_cod = int(payment_method == "COD")

    new_order = pd.DataFrame([{
        "order_value": order_value,
        "customer_past_orders": customer_past_orders,
        "address_quality_score": address_quality_score,
        "order_month": order_date.month,
        "order_day": order_date.day,
        "order_weekday": order_date.weekday(),
        "is_new_customer": is_new_customer,
        "poor_address": poor_address,
        "is_cod": is_cod
    }])

    probability = model.predict_proba(new_order)[0][1]

    action = recommend_action(probability)

    st.divider()

    st.subheader("Prediction Result")

    st.metric("RTO Risk", f"{probability * 100:.2f}%")

    st.progress(float(probability))

    st.subheader("Recommended Business Action")

    st.success(action)