
import streamlit as st
import pandas as pd

st.title("📍 Pincode RTO Analysis")

st.write(
    "Analyze RTO risk across different pincodes "
    "and identify high-risk delivery locations."
)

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

# Sort pincodes
pincode_analysis = pincode_analysis.sort_values(
    "rto_rate", ascending=False
)

# Highest and lowest risk
highest_risk = pincode_analysis.iloc[0]
lowest_risk = pincode_analysis.iloc[-1]

# Dashboard metrics
col1, col2 = st.columns(2)

col1.metric(
    "Highest RTO Pincode",
    str(highest_risk["pincode"]),
    f"{highest_risk['rto_rate']}% RTO"
)

col2.metric(
    "Lowest RTO Pincode",
    str(lowest_risk["pincode"]),
    f"{lowest_risk['rto_rate']}% RTO"
)

st.divider()

# Top 10 high-risk pincodes
st.subheader("Top 10 High-Risk Pincodes")

top_10 = pincode_analysis.head(10)

chart_data = top_10.set_index("pincode")["rto_rate"]

st.bar_chart(chart_data)

# Complete analysis table
st.subheader("Complete Pincode Performance")

st.dataframe(
    pincode_analysis,
    use_container_width=True,
    hide_index=True
)

st.warning(
    f"Highest observed RTO risk: "
    f"{highest_risk['pincode']} "
    f"({highest_risk['rto_rate']}%)."
)

st.caption(
    "Data source: Synthetic dataset | "
    "Pincode-level historical analysis."
)
