
import os
import pandas as pd

# =====================================================
# 1. FILE PATHS AND SHARED THRESHOLDS
# =====================================================

INPUT_PATH = "data/raw/rto_orders.csv"
OUTPUT_PATH = "data/processed/rto_features.csv"

HIGH_VALUE_THRESHOLD = 5000
HIGH_DISCOUNT_THRESHOLD = 25
POOR_ADDRESS_THRESHOLD = 3

# =====================================================
# 2. LOAD RAW DATA
# =====================================================

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "order_id",
    "order_date",
    "order_value",
    "customer_past_orders",
    "address_quality_score",
    "payment_method",
    "discount_percent",
    "is_rto"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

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
    df["address_quality_score"] <= POOR_ADDRESS_THRESHOLD
).astype(int)

df["is_cod"] = (
    df["payment_method"] == "COD"
).astype(int)

df["high_value_order"] = (
    df["order_value"] >= HIGH_VALUE_THRESHOLD
).astype(int)

df["high_value_cod"] = (
    (df["order_value"] >= HIGH_VALUE_THRESHOLD)
    & (df["payment_method"] == "COD")
).astype(int)

df["high_discount"] = (
    df["discount_percent"] >= HIGH_DISCOUNT_THRESHOLD
).astype(int)

# =====================================================
# 6. INTERACTION FEATURES
# =====================================================

df["cod_new_customer"] = (
    df["is_cod"] * df["is_new_customer"]
)

df["cod_new_high_value"] = (
    df["is_cod"]
    * df["is_new_customer"]
    * df["high_value_order"]
)

# =====================================================
# 7. DATA QUALITY CHECKS
# =====================================================

engineered_features = [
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
    "high_discount",
    "cod_new_customer",
    "cod_new_high_value"
]

if df[engineered_features].isnull().any().any():
    raise ValueError(
        "Missing values found in engineered features."
    )

if "rto_probability" in df.columns:
    raise ValueError(
        "Target leakage column found!"
    )

# =====================================================
# 8. SAVE PROCESSED DATA
# =====================================================

os.makedirs("data/processed", exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

# =====================================================
# 9. DATA QUALITY SUMMARY
# =====================================================

print("\nFEATURE ENGINEERING COMPLETED!")
print("--------------------------------")

print("Dataset shape:", df.shape)
print("Total orders:", len(df))
print("Total columns:", len(df.columns))

print("\nEngineered features:")
print(engineered_features)

print("\nShared thresholds:")
print("High-value order: ₹", HIGH_VALUE_THRESHOLD)
print("High discount:", HIGH_DISCOUNT_THRESHOLD, "%")
print("Poor address score:", POOR_ADDRESS_THRESHOLD, "or below")

print("\nMissing values:", df.isnull().sum().sum())
print("Target column available:", "is_rto" in df.columns)
print(
    "Probability leakage column:",
    "rto_probability" in df.columns
)

print("\nSaved processed dataset:", OUTPUT_PATH)
