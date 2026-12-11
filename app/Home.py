
from pathlib import Path

import streamlit as st
import pandas as pd


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RTO Risk Engine",
    page_icon="📦",
    layout="wide"
)

st.title("📦 RTO Risk Engine")
st.subheader("E-commerce Return-to-Origin Risk Analytics")

st.write(
    "An end-to-end analytics and machine learning system "
    "that estimates order RTO risk and recommends actions "
    "to help businesses manage potential RTO losses."
)


# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "rto_features.csv"
)


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "is_rto",
        "payment_method",
        "customer_past_orders",
        "product_category"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data["is_rto"] = pd.to_numeric(
        data["is_rto"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["is_rto"]
    )

    data = data[
        data["is_rto"].isin([0, 1])
    ].copy()

    if data.empty:
        raise ValueError(
            "No valid order records found in the dataset."
        )

    return data


try:
    df = load_data()

except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()


# --------------------------------------------------
# OVERALL BUSINESS METRICS
# --------------------------------------------------

total_orders = len(df)

rto_orders = int(df["is_rto"].sum())

non_rto_orders = total_orders - rto_orders

rto_percentage = (
    rto_orders / total_orders
) * 100

non_rto_percentage = (
    non_rto_orders / total_orders
) * 100


st.header("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Orders",
    f"{total_orders:,}"
)

col2.metric(
    "RTO Orders",
    f"{rto_orders:,}"
)

col3.metric(
    "Non-RTO Orders",
    f"{non_rto_orders:,}"
)

col4.metric(
    "RTO Rate",
    f"{rto_percentage:.2f}%"
)

st.caption(
    f"Non-RTO rate: {non_rto_percentage:.2f}%"
)

st.divider()


# --------------------------------------------------
# RTO RATE BY PAYMENT METHOD
# --------------------------------------------------

st.subheader("RTO Rate by Payment Method")

payment_analysis = (
    df.groupby("payment_method", dropna=False)["is_rto"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

payment_analysis.index = (
    payment_analysis.index
    .astype(str)
    .fillna("Unknown")
)

st.bar_chart(
    payment_analysis.rename("RTO Rate (%)")
)


# --------------------------------------------------
# RTO RATE BY CUSTOMER TYPE
# --------------------------------------------------

st.subheader("RTO Rate by Customer Type")

customer_data = df[
    ["customer_past_orders", "is_rto"]
].copy()

customer_data["customer_past_orders"] = pd.to_numeric(
    customer_data["customer_past_orders"],
    errors="coerce"
)

customer_data = customer_data.dropna(
    subset=["customer_past_orders"]
)

customer_data["customer_type"] = (
    customer_data["customer_past_orders"]
    .apply(
        lambda value:
        "New Customer"
        if value == 0
        else "Repeat Customer"
    )
)

customer_analysis = (
    customer_data.groupby("customer_type")["is_rto"]
    .mean()
    .mul(100)
    .reindex(["New Customer", "Repeat Customer"])
)

st.bar_chart(
    customer_analysis.rename("RTO Rate (%)")
)


# --------------------------------------------------
# RTO RATE BY PRODUCT CATEGORY
# --------------------------------------------------

st.subheader("RTO Rate by Product Category")

category_analysis = (
    df.groupby("product_category", dropna=False)["is_rto"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

category_analysis.index = (
    category_analysis.index
    .astype(str)
)

st.bar_chart(
    category_analysis.rename("RTO Rate (%)")
)


# --------------------------------------------------
# BUSINESS OBJECTIVE
# --------------------------------------------------

st.divider()

st.subheader("Business Objective")

st.write(
    "Identify orders with elevated RTO risk and help businesses "
    "choose appropriate actions such as:"
)

st.markdown(
    """
    - **SHIP:** Proceed with the order.
    - **WHATSAPP_CONFIRM:** Verify order details with the customer.
    - **PUSH_PREPAID:** Encourage prepaid payment.
    - **BLOCK_COD:** Restrict COD for selected high-risk orders.
    """
)

st.info(
    "The goal is to support better order decisions, "
    "reduce avoidable RTO losses, and improve operational efficiency."
)


# --------------------------------------------------
# DATA DISCLAIMER
# --------------------------------------------------

st.caption(
    "Data: 300,000 synthetic e-commerce orders. "
    "Non-RTO orders are treated as delivered for this dataset. "
    "All business findings are illustrative, not real-world measurements."
)

st.caption(
    "RTO Risk Engine | Portfolio Project"
)
