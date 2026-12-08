
import pandas as pd
import joblib
import os

# Business cost assumptions (in INR)
FORWARD_SHIPPING = 70
REVERSE_SHIPPING = 60
PACKAGING = 20
COD_FEE = 30

COST_PER_RTO = (
    FORWARD_SHIPPING
    + REVERSE_SHIPPING
    + PACKAGING
    + COD_FEE
)

# Simulation assumptions
HIGH_RISK_PERCENTAGE = 0.10
PREVENTION_RATE = 0.30

# Load processed dataset
df = pd.read_csv("data/processed/rto_features.csv")

# Load calibrated model
model = joblib.load("models/calibrated_rto_model.pkl")

# Features used during model training
features = [
    "order_value",
    "customer_past_orders",
    "address_quality_score",
    "order_month",
    "order_day",
    "order_weekday",
    "is_new_customer",
    "poor_address",
    "is_cod"
]

# Use the latest 20% as the holdout test period
df["order_date"] = pd.to_datetime(df["order_date"])
df = df.sort_values("order_date").reset_index(drop=True)

split_index = int(len(df) * 0.80)
test_df = df.iloc[split_index:].copy()

# Predict RTO risk using the calibrated model
test_df["predicted_rto_risk"] = model.predict_proba(
    test_df[features]
)[:, 1]

# Select the top 10% highest-risk orders
high_risk_count = max(
    1,
    int(len(test_df) * HIGH_RISK_PERCENTAGE)
)

high_risk_orders = test_df.nlargest(
    high_risk_count,
    "predicted_rto_risk"
)

# Estimate savings using observed historical RTO outcomes
observed_rto_orders = int(high_risk_orders["is_rto"].sum())

prevented_rto_orders = int(
    observed_rto_orders * PREVENTION_RATE
)

estimated_savings = prevented_rto_orders * COST_PER_RTO

# Display results
print("\nRTO BUSINESS SAVINGS SIMULATOR")
print("--------------------------------")

print("Test-period orders:", len(test_df))
print("High-risk orders:", high_risk_count)
print("Observed RTOs in high-risk group:", observed_rto_orders)
print("Prevention assumption:", f"{PREVENTION_RATE * 100:.0f}%")
print("Estimated prevented RTOs:", prevented_rto_orders)
print("Cost per RTO: Rs.", COST_PER_RTO)

print("\nEstimated Business Savings")
print("--------------------------")
print("Rs.", f"{estimated_savings:,.0f}")

# Save detailed high-risk orders
os.makedirs("reports", exist_ok=True)

high_risk_orders.to_csv(
    "reports/high_risk_orders.csv",
    index=False
)

print("\nHigh-risk orders saved to reports/high_risk_orders.csv")
print("\nSimulation completed successfully!")
