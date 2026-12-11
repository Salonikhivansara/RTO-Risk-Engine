
import os
import pandas as pd

# =====================================================
# 1. FILE PATHS
# =====================================================

INPUT_PATH = "data/raw/rto_orders.csv"
OUTPUT_PATH = "data/processed/rto_features.csv"

# =====================================================
# 2. LOAD RAW DATA
# =====================================================

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

df["order_date"] = pd.to_datetime(df["order_date"])

# Always process orders chronologically
df = df.sort_values(
    ["order_date", "order_id"]
).reset_index(drop=True)

# =====================================================
# 3. DATE FEATURES
# =====================================================

df["order_month"] = df["order_date"].dt.month
df["order_day"] = df["order_date"].dt.day
df["order_weekday"] = df["order_date"].dt.day_of_week
df["order_hour"] = df["order_date"].dt.hour

df["is_weekend"] = (
    df["order_weekday"] >= 5
).astype(int)

df["is_night_order"] = (
    (df["order_hour"] <= 5)
    | (df["order_hour"] >= 22)
).astype(int)

# =====================================================
# 4. CUSTOMER FEATURES
# =====================================================

df["is_new_customer"] = (
    df["customer_past_orders"] == 0
).astype(int)

df["is_repeat_customer"] = (
    df["customer_past_orders"] > 0
).astype(int)

# =====================================================
# 5. ADDRESS AND PAYMENT FEATURES
# =====================================================

df["poor_address"] = (
    df["address_quality_score"] <= 3
).astype(int)

df["is_cod"] = (
    df["payment_method"] == "COD"
).astype(int)

df["high_value_order"] = (
    df["order_value"] >= 3000
).astype(int)

df["high_value_cod"] = (
    (df["order_value"] >= 3000)
    & (df["payment_method"] == "COD")
).astype(int)

df["high_discount"] = (
    df["discount_percent"] >= 25
).astype(int)

# =====================================================
# 6. SAVE PROCESSED DATA
# =====================================================

os.makedirs("data/processed", exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

# =====================================================
# 7. DATA QUALITY SUMMARY
# =====================================================

print("\nFEATURE ENGINEERING COMPLETED!")
print("--------------------------------")

print("Dataset shape:", df.shape)
print("Total orders:", len(df))
print("Total features:", len(df.columns))

print("\nNew features:")
print([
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
])

print("\nMissing values:", df.isnull().sum().sum())
print("Target column available:", "is_rto" in df.columns)
print(
    "Probability leakage column:",
    "rto_probability" in df.columns
)

print("\nSaved processed dataset:", OUTPUT_PATH)
