
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

st.set_page_config(
    page_title="Pincode RTO Analysis",
    page_icon="📍",
    layout="wide"
)

st.title("📍 Pincode RTO Analysis")

st.write(
    "Analyze RTO risk across different pincodes "
    "and identify high-risk delivery locations."
)

st.caption(
    "Pincode analysis is based on historical outcomes "
    "in the synthetic dataset."
)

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

    df = pd.read_csv(data_path)

    required_columns = [
        "pincode",
        "order_id",
        "is_rto"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    # Preserve pincodes as text.
    # Remove unwanted decimal suffixes such as 721002.0.
    df["pincode"] = (
        df["pincode"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )

    # Convert target to numeric
    df["is_rto"] = pd.to_numeric(
        df["is_rto"],
        errors="coerce"
    )

    # Remove records without usable pincode or target
    df = df.dropna(
        subset=["pincode", "is_rto"]
    ).copy()

    df = df[
        (df["pincode"] != "")
        & (df["is_rto"].isin([0, 1]))
    ].copy()

    return df


try:
    df = load_data()

except Exception as error:
    st.error(f"Unable to load pincode data: {error}")
    st.stop()


if df.empty:
    st.error("No valid pincode records are available.")
    st.stop()


# --------------------------------------------------
# PINCODE-WISE RTO ANALYSIS
# --------------------------------------------------

pincode_analysis = (
    df.groupby("pincode")
    .agg(
        total_orders=("order_id", "count"),
        rto_orders=("is_rto", "sum"),
        rto_rate=("is_rto", "mean")
    )
    .reset_index()
)

pincode_analysis["rto_orders"] = (
    pincode_analysis["rto_orders"].astype(int)
)

pincode_analysis["rto_rate"] = (
    pincode_analysis["rto_rate"] * 100
).round(2)

pincode_analysis["total_orders"] = (
    pincode_analysis["total_orders"].astype(int)
)

# Sort by RTO rate, highest first
pincode_analysis = pincode_analysis.sort_values(
    by="rto_rate",
    ascending=False
).reset_index(drop=True)


if pincode_analysis.empty:
    st.error("Unable to calculate pincode-level performance.")
    st.stop()


# --------------------------------------------------
# HIGHEST AND LOWEST RTO PINCODES
# --------------------------------------------------

highest_risk = pincode_analysis.iloc[0]
lowest_risk = pincode_analysis.iloc[-1]

col1, col2 = st.columns(2)

col1.metric(
    "Highest RTO Pincode",
    highest_risk["pincode"],
    f"{highest_risk['rto_rate']:.2f}% RTO"
)

col2.metric(
    "Lowest RTO Pincode",
    lowest_risk["pincode"],
    f"{lowest_risk['rto_rate']:.2f}% RTO"
)

st.divider()


# --------------------------------------------------
# TOP 10 HIGH-RISK PINCODES
# --------------------------------------------------

st.subheader("Top 10 High-Risk Pincodes")

top_10 = pincode_analysis.head(10).copy()

chart_data = (
    top_10
    .set_index("pincode")["rto_rate"]
)

st.bar_chart(
    chart_data,
    y_label="RTO Rate (%)",
    x_label="Pincode"
)


# --------------------------------------------------
# COMPLETE PINCODE PERFORMANCE
# --------------------------------------------------

st.subheader("Complete Pincode Performance")

display_df = pincode_analysis.rename(
    columns={
        "pincode": "Pincode",
        "total_orders": "Total Orders",
        "rto_orders": "RTO Orders",
        "rto_rate": "RTO Rate (%)"
    }
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# KEY FINDING
# --------------------------------------------------

st.warning(
    f"Highest observed RTO risk: "
    f"{highest_risk['pincode']} "
    f"({highest_risk['rto_rate']:.2f}%)."
)

st.caption(
    "Data source: Synthetic dataset | "
    "Pincode-level historical analysis. "
    "Results describe this generated dataset and "
    "should not be interpreted as real-world location performance."
)
