
import sqlite3
import pandas as pd
import os

# Database path
db_path = os.path.join("data", "rto.db")

# Connect to SQLite
conn = sqlite3.connect(db_path)

# Load orders
df = pd.read_sql_query("SELECT * FROM orders", conn)

conn.close()

# Convert order date
df["order_date"] = pd.to_datetime(df["order_date"])

# Create date-based features
df["order_month"] = df["order_date"].dt.month
df["order_day"] = df["order_date"].dt.day
df["order_weekday"] = df["order_date"].dt.dayofweek

# Create customer features
df["is_new_customer"] = (
    df["customer_past_orders"] == 0
).astype(int)

# Create address risk feature
df["poor_address"] = (
    df["address_quality_score"] <= 3
).astype(int)

# Create payment feature
df["is_cod"] = (
    df["payment_method"] == "COD"
).astype(int)

# Display results
print("FEATURE ENGINEERING COMPLETED!")
print("Dataset shape:", df.shape)

print("\nNew features:")
print(df[[
    "order_month",
    "order_day",
    "order_weekday",
    "is_new_customer",
    "poor_address",
    "is_cod"
]].head())

# Save processed data
output_path = os.path.join("data", "processed", "rto_features.csv")

os.makedirs("data/processed", exist_ok=True)

df.to_csv(output_path, index=False)

print("\nProcessed data saved to:", output_path)
