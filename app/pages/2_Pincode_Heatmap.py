import streamlit as st
import pandas as pd

st.title("📍 Pincode RTO Analysis")

st.write("Analyze RTO risk across different pincodes.")

# Load data
df = pd.read_csv("data/processed/rto_features.csv")

# Calculate pincode-wise RTO analysis
pincode_analysis = (
    df.groupby("pincode")
    .agg(
        total_orders=("order_id", "count"),
        rto_orders=("is_rto", "sum"),
        rto_rate=("is_rto", "mean")
    )
    .reset_index()
)

pincode_analysis["rto_rate"] = (
    pincode_analysis["rto_rate"] * 100
).round(2)

# Display analysis
st.subheader("Pincode Performance")

st.dataframe(
    pincode_analysis.sort_values(
        "rto_rate", ascending=False
    ),
    use_container_width=True
)

# Chart
st.subheader("RTO Rate by Pincode")

chart_data = pincode_analysis.set_index("pincode")["rto_rate"]

st.bar_chart(chart_data)

# Highest RTO pincode
highest_risk = pincode_analysis.loc[
    pincode_analysis["rto_rate"].idxmax()
]

st.warning(
    f"Highest RTO pincode: {highest_risk['pincode']} "
    f"with {highest_risk['rto_rate']}% RTO rate."
)