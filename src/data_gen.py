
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

INITIAL_CUSTOMERS = 30_000
NEW_CUSTOMER_RATE = 0.18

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
# 3. RISK ASSUMPTIONS
# =====================================================

# Synthetic assumptions for this portfolio dataset.

COURIER_RISK = {
    "Delhivery": 0.00,
    "BlueDart": -0.10,
    "Ecom Express": 0.10,
    "Xpressbees": 0.05,
    "DTDC": 0.07,
    "Ekart": -0.05,
    "Shadowfax": 0.12,
    "India Post": 0.15
}

ZONE_RISK = {
    "Metro": -0.10,
    "Urban": 0.00,
    "Semi-Urban": 0.10,
    "Remote": 0.20
}

CATEGORY_RISK = {
    "Fashion": 0.08,
    "Electronics": 0.00,
    "Beauty": -0.05,
    "Home": 0.02,
    "Footwear": 0.06,
    "Accessories": 0.03
}

BRAND_RISK = {
    "Brand_A": 0.00,
    "Brand_B": -0.05,
    "Brand_C": 0.08
}

# =====================================================
# 4. GENERATE REALISTIC ORDER DATES
# =====================================================

start = pd.Timestamp(START_DATE)
end = pd.Timestamp(END_DATE)

all_days = pd.date_range(start, end, freq="D")

weekday_weights = {
    0: 1.00,
    1: 1.00,
    2: 1.02,
    3: 1.05,
    4: 1.12,
    5: 1.20,
    6: 1.10
}

day_weights = np.array([
    weekday_weights[day.weekday()]
    for day in all_days
], dtype=float)

# Synthetic sale-period demand peaks.
for index, day in enumerate(all_days):
    if day.month in [10, 11] and day.day <= 15:
        day_weights[index] *= 1.35

    if day.month in [3, 8] and day.day <= 5:
        day_weights[index] *= 1.20

day_probabilities = day_weights / day_weights.sum()

selected_days = rng.choice(
    all_days.to_numpy(),
    size=TOTAL_ORDERS,
    p=day_probabilities
)

selected_days = pd.to_datetime(selected_days)

# Order volume varies by hour.
hour_weights = np.array([
    0.20, 0.10, 0.06, 0.04, 0.04, 0.06,
    0.12, 0.25, 0.55, 0.90, 1.10, 1.15,
    1.10, 1.00, 0.95, 1.00, 1.10, 1.30,
    1.50, 1.60, 1.45, 1.15, 0.75, 0.40
])

hour_probabilities = hour_weights / hour_weights.sum()

selected_hours = rng.choice(
    np.arange(24),
    size=TOTAL_ORDERS,
    p=hour_probabilities
)

order_dates = (
    selected_days
    + pd.to_timedelta(selected_hours, unit="h")
    + pd.to_timedelta(
        rng.integers(0, 60, TOTAL_ORDERS),
        unit="m"
    )
    + pd.to_timedelta(
        rng.integers(0, 60, TOTAL_ORDERS),
        unit="s"
    )
)

order_dates = pd.Series(order_dates).sort_values().reset_index(drop=True)

# =====================================================
# 5. GENERATE CUSTOMER HISTORY
# =====================================================

# Existing customers have previous order history
# before the dataset starts.

customer_history = {
    customer_id: int(previous_orders)
    for customer_id, previous_orders in zip(
        range(10_000, 10_000 + INITIAL_CUSTOMERS),
        rng.integers(1, 6, INITIAL_CUSTOMERS)
    )
}

# Keep a list of existing customer IDs.
active_customer_ids = list(customer_history.keys())

customer_ids = []
past_order_counts = []

next_customer_id = 10_000 + INITIAL_CUSTOMERS

for _ in range(TOTAL_ORDERS):

    # Introduce new customers throughout the year.
    create_new_customer = (
        rng.random() < NEW_CUSTOMER_RATE
    )

    if create_new_customer:
        customer_id = next_customer_id
        next_customer_id += 1

        customer_history[customer_id] = 0
        active_customer_ids.append(customer_id)

    else:
        random_index = rng.integers(
            0, len(active_customer_ids)
        )

        customer_id = active_customer_ids[random_index]

    previous_orders = customer_history[customer_id]

    customer_ids.append(customer_id)
    past_order_counts.append(previous_orders)

    customer_history[customer_id] += 1

# =====================================================
# 6. GENERATE ORDER ATTRIBUTES
# =====================================================

payment_method = rng.choice(
    ["COD", "Prepaid"],
    TOTAL_ORDERS,
    p=[0.65, 0.35]
)

order_value = np.clip(
    rng.lognormal(
        mean=np.log(2200),
        sigma=0.75,
        size=TOTAL_ORDERS
    ),
    300,
    15000
).round(0).astype(int)

product_category = rng.choice(
    CATEGORIES,
    TOTAL_ORDERS,
    p=[0.30, 0.15, 0.15, 0.15, 0.15, 0.10]
)

brand = rng.choice(
    BRANDS,
    TOTAL_ORDERS,
    p=[0.40, 0.35, 0.25]
)

courier_partner = rng.choice(
    COURIERS,
    TOTAL_ORDERS
)

address_quality_score = rng.integers(
    1, 11, TOTAL_ORDERS
)

discount_percent = rng.choice(
    [0, 5, 10, 15, 20, 25, 30, 40, 50],
    TOTAL_ORDERS,
    p=[0.12, 0.08, 0.14, 0.16, 0.16, 0.14, 0.10, 0.06, 0.04]
)

zone_names = list(PINCODE_ZONES.keys())

pincode_zone = rng.choice(
    zone_names,
    TOTAL_ORDERS,
    p=[0.35, 0.35, 0.20, 0.10]
)

pincode = [
    rng.choice(PINCODE_ZONES[zone])
    for zone in pincode_zone
]

# =====================================================
# 7. BUILD RAW DATAFRAME
# =====================================================

data = pd.DataFrame({
    "order_id": np.arange(1, TOTAL_ORDERS + 1),
    "order_date": order_dates,
    "customer_id": customer_ids,
    "payment_method": payment_method,
    "order_value": order_value,
    "product_category": product_category,
    "brand": brand,
    "courier_partner": courier_partner,
    "address_quality_score": address_quality_score,
    "discount_percent": discount_percent,
    "pincode_zone": pincode_zone,
    "pincode": pincode,
    "customer_past_orders": past_order_counts
})

# =====================================================
# 8. DERIVE RISK FACTORS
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

order_hour = data["order_date"].dt.hour

night_order = (
    (order_hour <= 5)
    | (order_hour >= 22)
).astype(int)

weekend_order = (
    data["order_date"].dt.dayofweek >= 5
).astype(int)

high_value_order = (
    data["order_value"] >= 5000
).astype(int)

high_value_cod = (
    (data["order_value"] >= 5000)
    & (data["payment_method"] == "COD")
).astype(int)

high_discount = (
    data["discount_percent"] >= 25
).astype(int)

# =====================================================
# 9. ADD BUSINESS RISK EFFECTS
# =====================================================

courier_effect = data["courier_partner"].map(COURIER_RISK)

zone_effect = data["pincode_zone"].map(ZONE_RISK)

category_effect = data["product_category"].map(CATEGORY_RISK)

brand_effect = data["brand"].map(BRAND_RISK)

# Risk interactions.
cod_new_customer = is_cod * is_new_customer

cod_new_high_value = (
    is_cod * is_new_customer * high_value_order
)

courier_zone_interaction = (
    data["courier_partner"].map({
        "Delhivery": 0.00,
        "BlueDart": -0.03,
        "Ecom Express": 0.04,
        "Xpressbees": 0.02,
        "DTDC": 0.01,
        "Ekart": -0.02,
        "Shadowfax": 0.05,
        "India Post": 0.06
    })
    * data["pincode_zone"].map({
        "Metro": 0.50,
        "Urban": 0.75,
        "Semi-Urban": 1.00,
        "Remote": 1.25
    })
)

discount_category_interaction = (
    high_discount
    * data["product_category"].map({
        "Fashion": 0.12,
        "Electronics": -0.02,
        "Beauty": -0.08,
        "Home": 0.03,
        "Footwear": 0.10,
        "Accessories": 0.06
    })
)

# =====================================================
# 10. GENERATE SYNTHETIC RTO PROBABILITY
# =====================================================

logit = (
    -3.40
    + 1.75 * is_cod
    + 0.55 * is_new_customer
    + 0.55 * poor_address
    + 0.25 * night_order
    + 0.20 * high_value_order
    + 0.25 * high_discount
    + 0.08 * weekend_order
    + 0.35 * cod_new_customer
    + 0.55 * cod_new_high_value
    + courier_effect
    + zone_effect
    + category_effect
    + brand_effect
    + courier_zone_interaction
    + discount_category_interaction
    + rng.normal(0, 0.35, TOTAL_ORDERS)
)

rto_probability = 1 / (1 + np.exp(-logit))

# Do not save the hidden probability.
data["is_rto"] = rng.binomial(
    1,
    rto_probability
)

# =====================================================
# 11. FINAL CHRONOLOGICAL SORT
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
    output_folder,
    "rto_orders.csv"
)

data.to_csv(output_file, index=False)

# =====================================================
# 13. DISPLAY DATA QUALITY SUMMARY
# =====================================================

print("\nRTO V3 DATA GENERATION COMPLETED!")
print("----------------------------------")

print("Total orders:", len(data))
print("Total columns:", len(data.columns))
print("Unique customers:", data["customer_id"].nunique())
print("Unique pincodes:", data["pincode"].nunique())
print("Unique couriers:", data["courier_partner"].nunique())

print("\nRTO orders:", int(data["is_rto"].sum()))

print(
    "Overall RTO percentage:",
    round(data["is_rto"].mean() * 100, 2),
    "%"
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

print("\nMonthly new-customer percentage:")
monthly_new_customers = data.assign(
    month=data["order_date"].dt.to_period("M"),
    is_new=data["customer_past_orders"].eq(0)
).groupby("month")["is_new"].mean() * 100

print(monthly_new_customers.round(2))

print("\nNight order percentage:")
night_percentage = (
    (data["order_date"].dt.hour <= 5)
    | (data["order_date"].dt.hour >= 22)
).mean() * 100

print(round(night_percentage, 2), "%")

print("\nMissing values:", data.isnull().sum().sum())
print("Duplicate order IDs:", data["order_id"].duplicated().sum())
print("Saved file:", output_file)
