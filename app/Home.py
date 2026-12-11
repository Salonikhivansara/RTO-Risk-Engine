
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="RTO Risk Engine",
    page_icon="📦",
    layout="wide"
)

st.title("📦 RTO Risk Engine")
st.subheader("E-commerce Return to Origin Risk Analytics")

st.write(
    "An intelligent system to identify risky orders "
    "and estimate potential RTO losses."
)

# Load dataset
df = pd.read_csv("data/processed/rto_features.csv")

# Calculate metrics
total_orders = len(df)
rto_orders = df["is_rto"].sum()
delivered_orders = total_orders - rto_orders
rto_percentage = (rto_orders / total_orders) * 100

# Dashboard metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Orders", f"{total_orders:,}")
col2.metric("RTO Orders", f"{rto_orders:,}")
col3.metric("Delivered Orders", f"{delivered_orders:,}")
col4.metric("RTO Rate", f"{rto_percentage:.2f}%")

st.divider()

st.header("Business Overview")

# Payment method analysis
payment_analysis = (
    df.groupby("payment_method")["is_rto"]
    .mean()
    .mul(100)
    .round(2)
)

st.subheader("RTO Rate by Payment Method")
st.bar_chart(payment_analysis)

# Customer type analysis
df["customer_type"] = df["customer_past_orders"].apply(
    lambda x: "New Customer" if x == 0 else "Repeat Customer"
)

customer_analysis = (
    df.groupby("customer_type")["is_rto"]
    .mean()
    .mul(100)
    .round(2)
)

st.subheader("RTO Rate by Customer Type")
st.bar_chart(customer_analysis)

# Product category analysis
category_analysis = (
    df.groupby("product_category")["is_rto"]
    .mean()
    .mul(100)
    .round(2)
)

st.subheader("RTO Rate by Product Category")
st.bar_chart(category_analysis)

st.info(
    "Business Goal: Identify high-risk COD orders "
    "and recommend actions to reduce RTO losses."
)

st.caption(
    "Project: RTO Risk Engine | Data: Synthetic dataset"
)
