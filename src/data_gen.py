
import os
import numpy as np
import pandas as pd

# Reproducible random data
np.random.seed(42)

# Project settings
TOTAL_ORDERS = 300_000
START_DATE = "2025-12-01"
END_DATE = "2026-11-30"

# Generate order dates
order_dates = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    periods=TOTAL_ORDERS
)

# Generate order information
data = pd.DataFrame({
    "order_id": range(1, TOTAL_ORDERS + 1),
    "order_date": order_dates,
    "customer_id": np.random.randint(10000, 50000, TOTAL_ORDERS),
    "pincode": np.random.choice(
        [400001, 400002, 411001, 411002, 110001,
         110002, 560001, 560002, 700001, 700002],
        TOTAL_ORDERS
    ),
    "payment_method": np.random.choice(
        ["COD", "Prepaid"], TOTAL_ORDERS, p=[0.65, 0.35]
    ),
    "order_value": np.random.randint(300, 5000, TOTAL_ORDERS),
    "product_category": np.random.choice(
        ["Fashion", "Electronics", "Beauty", "Home", "Footwear"],
        TOTAL_ORDERS
    ),
    "courier_partner": np.random.choice(
        ["Delhivery", "BlueDart", "Ecom Express", "Xpressbees"],
        TOTAL_ORDERS
    ),
    "customer_past_orders": np.random.randint(0, 15, TOTAL_ORDERS),
    "address_quality_score": np.random.randint(1, 11, TOTAL_ORDERS)
})

# Create risk factors
cod_risk = (data["payment_method"] == "COD").astype(int)
new_customer_risk = (data["customer_past_orders"] == 0).astype(int)
poor_address_risk = (data["address_quality_score"] <= 3).astype(int)

# Generate hidden RTO probability
rto_probability = (
    0.08
    + 0.25 * cod_risk
    + 0.15 * new_customer_risk
    + 0.20 * poor_address_risk
    + np.random.normal(0, 0.08, TOTAL_ORDERS)
)

rto_probability = np.clip(rto_probability, 0.02, 0.95)

# Generate RTO outcome
data["rto_probability"] = rto_probability
data["is_rto"] = np.random.binomial(1, rto_probability)

# Create output folder
output_folder = os.path.join("data", "raw")
os.makedirs(output_folder, exist_ok=True)

# Save CSV
output_file = os.path.join(output_folder, "rto_orders.csv")
data.to_csv(output_file, index=False)

# Display results
print("RTO DATA GENERATION COMPLETED!")
print("Total orders:", len(data))
print("Total columns:", len(data.columns))
print("RTO orders:", data["is_rto"].sum())
print("RTO percentage:", round(data["is_rto"].mean() * 100, 2), "%")
print("Saved file:", output_file)
