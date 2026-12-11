
from pathlib import Path

import streamlit as st
import pandas as pd


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Courier Comparison",
    page_icon="🚚",
    layout="wide"
)

st.title("Courier Partner Comparison")

st.write(
    "Compare courier partners based on order volume, "
    "delivery performance, and Return to Origin (RTO) rates."
)


# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "raw" / "rto_orders.csv"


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
        "order_id",
        "courier_partner",
        "is_rto"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data["courier_partner"] = (
        data["courier_partner"]
        .astype("string")
        .str.strip()
    )

    data["is_rto"] = pd.to_numeric(
        data["is_rto"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["courier_partner", "is_rto"]
    )

    data = data[
        (data["courier_partner"] != "")
        & (data["is_rto"].isin([0, 1]))
    ].copy()

    if data.empty:
        raise ValueError(
            "No valid courier records found in the dataset."
        )

    return data


try:
    df = load_data()

except Exception as error:
    st.error(f"Unable to load courier data: {error}")
    st.stop()


# --------------------------------------------------
# COURIER PERFORMANCE CALCULATIONS
# --------------------------------------------------

courier_stats = (
    df.groupby("courier_partner")
    .agg(
        total_orders=("order_id", "count"),
        rto_orders=("is_rto", "sum")
    )
    .reset_index()
)

courier_stats["delivered_orders"] = (
    courier_stats["total_orders"]
    - courier_stats["rto_orders"]
)

courier_stats["rto_rate"] = (
    courier_stats["rto_orders"]
    / courier_stats["total_orders"]
    * 100
)

courier_stats["delivery_rate"] = (
    courier_stats["delivered_orders"]
    / courier_stats["total_orders"]
    * 100
)

courier_stats["rto_orders"] = (
    courier_stats["rto_orders"].astype(int)
)

courier_stats["delivered_orders"] = (
    courier_stats["delivered_orders"].astype(int)
)

courier_stats = courier_stats.sort_values(
    "rto_rate",
    ascending=True
).reset_index(drop=True)


# --------------------------------------------------
# OVERALL PERFORMANCE
# --------------------------------------------------

total_orders = len(df)
total_rto = int(df["is_rto"].sum())
total_delivered = total_orders - total_rto

overall_rto_rate = (
    total_rto / total_orders * 100
)

st.subheader("Courier Performance Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Courier Partners",
    f"{len(courier_stats):,}"
)

col2.metric(
    "Total Orders",
    f"{total_orders:,}"
)

col3.metric(
    "RTO Orders",
    f"{total_rto:,}"
)

col4.metric(
    "Overall RTO Rate",
    f"{overall_rto_rate:.2f}%"
)

st.divider()


# --------------------------------------------------
# PERFORMANCE TABLE
# --------------------------------------------------

st.subheader("Courier Performance Table")

display_df = courier_stats[
    [
        "courier_partner",
        "total_orders",
        "delivered_orders",
        "rto_orders",
        "delivery_rate",
        "rto_rate"
    ]
].copy()

display_df = display_df.rename(
    columns={
        "courier_partner": "Courier Partner",
        "total_orders": "Total Orders",
        "delivered_orders": "Non-RTO Orders",
        "rto_orders": "RTO Orders",
        "delivery_rate": "Non-RTO Rate (%)",
        "rto_rate": "RTO Rate (%)"
    }
)

display_df["Non-RTO Rate (%)"] = (
    display_df["Non-RTO Rate (%)"].map(
        lambda value: f"{value:.2f}%"
    )
)

display_df["RTO Rate (%)"] = (
    display_df["RTO Rate (%)"].map(
        lambda value: f"{value:.2f}%"
    )
)

for column in [
    "Total Orders",
    "Non-RTO Orders",
    "RTO Orders"
]:
    display_df[column] = display_df[column].map(
        lambda value: f"{value:,}"
    )

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Non-RTO orders are calculated as total orders minus RTO orders. "
    "They are treated as delivered for this synthetic dataset."
)

st.divider()


# --------------------------------------------------
# RTO RATE CHART
# --------------------------------------------------

st.subheader("RTO Rate by Courier")

rto_chart = courier_stats.set_index(
    "courier_partner"
)[["rto_rate"]].rename(
    columns={"rto_rate": "RTO Rate (%)"}
)

st.bar_chart(rto_chart)


# --------------------------------------------------
# DELIVERY RATE CHART
# --------------------------------------------------

st.subheader("Non-RTO Rate by Courier")

delivery_chart = courier_stats.set_index(
    "courier_partner"
)[["delivery_rate"]].rename(
    columns={"delivery_rate": "Non-RTO Rate (%)"}
)

st.bar_chart(delivery_chart)


# --------------------------------------------------
# KEY FINDINGS
# --------------------------------------------------

best_courier = courier_stats.iloc[0]
highest_rto_courier = courier_stats.iloc[-1]

best_delivery = courier_stats.loc[
    courier_stats["delivery_rate"].idxmax()
]

st.divider()

st.subheader("Key Findings")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Lowest RTO Rate",
    f"{best_courier['rto_rate']:.2f}%",
    help=str(best_courier["courier_partner"])
)

col2.metric(
    "Highest RTO Rate",
    f"{highest_rto_courier['rto_rate']:.2f}%",
    help=str(highest_rto_courier["courier_partner"])
)

col3.metric(
    "Highest Non-RTO Rate",
    f"{best_delivery['delivery_rate']:.2f}%",
    help=str(best_delivery["courier_partner"])
)


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.caption(
    "Important: This project uses synthetic data. "
    "Courier comparisons are illustrative and do not establish "
    "real-world courier performance."
)
