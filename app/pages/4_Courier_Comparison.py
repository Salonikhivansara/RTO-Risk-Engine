
import streamlit as st
import pandas as pd

st.title("🚚 Courier Partner Comparison")

st.write(
    "Compare courier partners based on order delivery "
    "and Return to Origin (RTO) performance."
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/raw/rto_orders.csv")

df = load_data()

# Calculate courier performance
courier_stats = (
    df.groupby("courier_partner")
    .agg(
        total_orders=("order_id", "count"),
        rto_orders=("is_rto", "sum")
    )
    .reset_index()
)

courier_stats["delivered_orders"] = (
    courier_stats["total_orders"] - courier_stats["rto_orders"]
)

courier_stats["rto_rate"] = (
    courier_stats["rto_orders"] /
    courier_stats["total_orders"] * 100
)

courier_stats["delivery_rate"] = (
    courier_stats["delivered_orders"] /
    courier_stats["total_orders"] * 100
)

courier_stats = courier_stats.sort_values(
    "rto_rate", ascending=True
)

# Summary metrics
st.subheader("Courier Performance Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Courier Partners", len(courier_stats))
col2.metric("Total Orders", f"{len(df):,}")
col3.metric(
    "Overall RTO Rate",
    f"{df['is_rto'].mean() * 100:.2f}%"
)

st.divider()

# Performance table
st.subheader("Courier Performance Table")

display_df = courier_stats.copy()

display_df["rto_rate"] = display_df["rto_rate"].round(2)
display_df["delivery_rate"] = display_df["delivery_rate"].round(2)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

# RTO comparison chart
st.subheader("RTO Rate by Courier")

st.bar_chart(
    courier_stats.set_index("courier_partner")["rto_rate"]
)

# Delivery comparison chart
st.subheader("Delivery Rate by Courier")

st.bar_chart(
    courier_stats.set_index("courier_partner")["delivery_rate"]
)

# Best and highest RTO courier
best_courier = courier_stats.iloc[0]
highest_rto_courier = courier_stats.iloc[-1]

# Highest delivery rate
best_delivery = courier_stats.loc[
    courier_stats["delivery_rate"].idxmax()
]

st.divider()

st.subheader("Key Findings")

st.write(
    f"Lowest RTO rate: **{best_courier['courier_partner']}** "
    f"({best_courier['rto_rate']:.2f}%)"
)

st.write(
    f"Highest RTO rate: **{highest_rto_courier['courier_partner']}** "
    f"({highest_rto_courier['rto_rate']:.2f}%)"
)

st.write(
    f"Highest delivery rate: **{best_delivery['courier_partner']}** "
    f"({best_delivery['delivery_rate']:.2f}%)"
)

st.caption(
    "Note: This project uses synthetic data. Courier comparisons "
    "are illustrative and do not establish real-world courier performance."
)
