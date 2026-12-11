
from pathlib import Path

import pandas as pd
import joblib

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "rto_features.csv"
MODEL_PATH = BASE_DIR / "models" / "calibrated_rto_model.pkl"
REPORTS_DIR = BASE_DIR / "reports"

# Business cost assumption (INR)
COST_PER_RTO = 180

# Simulation assumptions
HIGH_RISK_PERCENTAGE = 0.10
PREVENTION_RATE = 0.30

# Same 16 features used during model training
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
    "high_discount"
]

# Load processed dataset
print("Loading processed dataset...")
df = pd.read_csv(DATA_PATH)

df["order_date"] = pd.to_datetime(df["order_date"])
df = df.sort_values("order_date").reset_index(drop=True)

# Load calibrated model
print("Loading calibrated model...")
model = joblib.load(MODEL_PATH)

# Latest 20% chronological holdout test period
split_index = int(len(df) * 0.80)
test_df = df.iloc[split_index:].copy()

# Predict RTO risk
print("Predicting RTO risk...")
test_df["predicted_rto_risk"] = model.predict_proba(
    test_df[FEATURES]
)[:, 1]

# Select top 10% highest-risk orders
high_risk_count = max(
    1,
    int(len(test_df) * HIGH_RISK_PERCENTAGE)
)

high_risk_orders = test_df.nlargest(
    high_risk_count,
    "predicted_rto_risk"
).copy()

# Historical RTO outcomes in the high-risk group
observed_rto_orders = int(
    high_risk_orders["is_rto"].sum()
)

# Illustrative prevention estimate
prevented_rto_orders = int(
    observed_rto_orders * PREVENTION_RATE
)

estimated_savings = prevented_rto_orders * COST_PER_RTO

# Display results
print("\nRTO BUSINESS SAVINGS SIMULATOR")
print("--------------------------------")

print("Test-period orders:", f"{len(test_df):,}")
print("High-risk orders:", f"{high_risk_count:,}")
print("Observed RTOs in high-risk group:", f"{observed_rto_orders:,}")
print("Prevention assumption:", f"{PREVENTION_RATE * 100:.0f}%")
print("Estimated prevented RTOs:", f"{prevented_rto_orders:,}")
print("Assumed cost per RTO: Rs.", COST_PER_RTO)

print("\nEstimated Gross Business Savings")
print("--------------------------------")
print("Rs.", f"{estimated_savings:,.0f}")

print(
    "\nNote: This is an illustrative historical estimate. "
    "It assumes the prevention rate is achieved and excludes "
    "intervention costs and other indirect costs."
)

# Save high-risk orders
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORTS_DIR / "high_risk_orders.csv"

high_risk_orders.to_csv(
    output_path,
    index=False
)

print("\nHigh-risk orders saved to:", output_path)
print("\nSimulation completed successfully!")
