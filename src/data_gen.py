
import os
import numpy as np
import pandas as pd

# =====================================================
# 1. PROJECT SETTINGS
# =====================================================

RANDOM_SEED = 42
TOTAL_ORDERS = 300_000

START_DATE = "2025-12-01"
END_DATE = "2026-11-30"

rng = np.random.default_rng(RANDOM_SEED)

# =====================================================
# 2. BUSINESS DATA OPTIONS
# =====================================================

PINCODE_ZONES = {
    "Metro": [400001, 400002, 400003, 110001, 110002,
              560001, 560002, 700001, 700002, 600001],
    "Urban": [411001, 411002, 411003, 411004, 500001,
              500002, 380001, 380002, 302001, 302002],
    "Semi-Urban": [422001, 422002, 423001, 423002,
                   431001, 431002, 440001, 440002],
    "Remote": [413001, 413002, 414001, 415001,
               416001, 416002, 721001, 721002]
}

COURIERS = [
    "Delhivery", "BlueDart", "Ecom Express",
    "Xpressbees", "DTDC", "Ekart",
    "Shadowfax", "India Post"
]

CATEGORIES = [
    "Fashion", "Electronics", "Beauty",
    "Home", "Footwear", "Accessories"
]

BRANDS = ["Brand_A", "Brand_B", "Brand_C"]

# =====================================================
# 3. GENERATE ORDER DATES
# =====================================================

start = pd.Timestamp(START_DATE)
end = pd.Timestamp(END_DATE)

random_seconds = rng.integers(
    0,
    int((end - start).total_seconds()) + 1,
    TOTAL_ORDERS
)

order_dates = start + pd.to_timedelta(
    random_seconds, unit="s"
)

# =====================================================
# 4. GENERATE BASIC ORDER INFORMATION
# =====================================================

data = pd.DataFrame({
    "order_id": np.arange(1, TOTAL_ORDERS + 1),
    "order_date": order_dates,
    "customer_id": rng.integers(
        10000, 60000, TOTAL_ORDERS
    ),
    "payment_method": rng.choice(
        ["COD", "Prepaid"],
        TOTAL_ORDERS,
        p=[0.65, 0.35]
    ),
    "order_value": rng.integers(
        300, 5001, TOTAL_ORDERS
    ),
    "product_category": rng.choice(
        CATEGORIES, TOTAL_ORDERS
    ),
    "brand": rng.choice(
        BRANDS, TOTAL_ORDERS
    ),
    "courier_partner": rng.choice(
        COURIERS, TOTAL_ORDERS
    ),
    "address_quality_score": rng.integers(
        1, 11, TOTAL_ORDERS
    ),
    "discount_percent": rng.choice(
        [0, 5, 10, 15, 20, 25, 30],
        TOTAL_ORDERS
    )
})

# =====================================================
# 5. GENERATE PINCODES AND ZONES
# =====================================================

zone_names = list(PINCODE_ZONES.keys())

zone_weights = [0.35, 0.35, 0.20, 0.10]

data["pincode_zone"] = rng.choice(
    zone_names,
    TOTAL_ORDERS,
    p=zone_weights
)

data["pincode"] = [
    rng.choice(PINCODE_ZONES[zone])
    for zone in data["pincode_zone"]
]

# =====================================================
# 6. GENERATE CUSTOMER HISTORY
# =====================================================

data = data.sort_values(
    ["customer_id", "order_date"]
).reset_index(drop=True)

data["customer_past_orders"] = (
    data.groupby("customer_id").cumcount()
)

# =====================================================
# 7. CREATE HIDDEN RISK FACTORS
# =====================================================

is_cod = (
    data["payment_method"] == "COD"
).astype(int)

is_new_customer = (
    data["customer_past_orders"] == 0
).astype(int)

poor_address = (
    data["address_quality_score"] <= 3
).astype(int)

night_order = (
    data["order_date"].dt.hour.between(0, 5)
    | data["order_date"].dt.hour >= 22
).astype(int)

weekend_order = (
    data["order_date"].dt.dayofweek >= 5
).astype(int)

high_value_cod = (
    (data["order_value"] >= 3000)
    & (data["payment_method"] == "COD")
).astype(int)

# =====================================================
# 8. COURIER AND ZONE RISK
# =====================================================

courier_risk = {
    "Delhivery": 0.00,
    "BlueDart": -0.04,
    "Ecom Express": 0.04,
    "Xpressbees": 0.02,
    "DTDC": 0.03,
    "Ekart": -0.02,
    "Shadowfax": 0.05,
    "India Post": 0.06
}

zone_risk = {
    "Metro": -0.04,
    "Urban": 0.00,
    "Semi-Urban": 0.05,
    "Remote": 0.10
}

category_risk = {
    "Fashion": 0.05,
    "Electronics": 0.00,
    "Beauty": -0.02,
    "Home": 0.01,
    "Footwear": 0.04,
    "Accessories": 0.02
}

# =====================================================
# 9. GENERATE RTO PROBABILITY
# =====================================================

logit = (
    -2.30
    + 1.00 * is_cod
    + 0.55 * is_new_customer
    + 0.70 * poor_address
    + 0.35 * night_order
    + 0.30 * high_value_cod
    + 0.15 * weekend_order
    + 0.30 * data["discount_percent"].ge(25).astype(int)
    + data["courier_partner"].map(courier_risk)
    + data["pincode_zone"].map(zone_risk)
    + data["product_category"].map(category_risk)
    + rng.normal(0, 0.30, TOTAL_ORDERS)
)

rto_probability = 1 / (1 + np.exp(-logit))

# =====================================================
# 10. GENERATE RTO OUTCOME
# =====================================================

data["is_rto"] = rng.binomial(
    1, rto_probability
)

# Hidden probability is deliberately NOT saved.

# =====================================================
# 11. RESTORE CHRONOLOGICAL ORDER
# =====================================================

data = data.sort_values(
    ["order_date", "order_id"]
).reset_index(drop=True)

# =====================================================
# 12. SAVE RAW DATA
# =====================================================

output_folder = os.path.join("data", "raw")
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(
    output_folder, "rto_orders.csv"
)

data.to_csv(output_file, index=False)

# =====================================================
# 13. DISPLAY DATA QUALITY SUMMARY
# =====================================================

print("\nRTO DATA GENERATION COMPLETED!")
print("--------------------------------")
print("Total orders:", len(data))
print("Total columns:", len(data.columns))
print("Unique customers:", data["customer_id"].nunique())
print("Unique pincodes:", data["pincode"].nunique())
print("Unique couriers:", data["courier_partner"].nunique())

print(
    "RTO orders:",
    data["is_rto"].sum()
)

print(
    "Overall RTO percentage:",
    round(data["is_rto"].mean() * 100, 2), "%"
)

print("\nRTO percentage by payment method:")
print(
    (data.groupby("payment_method")["is_rto"].mean() * 100)
    .round(2)
)

print("\nRTO percentage by pincode zone:")
print(
    (data.groupby("pincode_zone")["is_rto"].mean() * 100)
    .round(2)
)

print("\nMissing values:", data.isnull().sum().sum())
print("Saved file:", output_file)
