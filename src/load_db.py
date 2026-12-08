
import sqlite3
import pandas as pd
import os

# File paths
csv_path = os.path.join("data", "raw", "rto_orders.csv")
db_path = os.path.join("data", "rto.db")

# Check CSV exists
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"CSV file not found: {csv_path}")

# Read CSV
print("Reading CSV file...")
df = pd.read_csv(csv_path)

# Connect to SQLite database
print("Connecting to SQLite database...")
conn = sqlite3.connect(db_path)

# Load data into orders table
df.to_sql("orders", conn, if_exists="replace", index=False)

# Verify records
total_records = pd.read_sql_query(
    "SELECT COUNT(*) AS total_records FROM orders",
    conn
)

print("\nDATABASE LOADING COMPLETED!")
print("Total records loaded:", total_records.iloc[0, 0])
print("Database location:", db_path)

conn.close()

# Verify database using SQL
conn = sqlite3.connect(db_path)

query = """
SELECT
    payment_method,
    COUNT(*) AS total_orders,
    ROUND(AVG(is_rto) * 100, 2) AS rto_percentage
FROM orders
GROUP BY payment_method;
"""

result = pd.read_sql_query(query, conn)

print("\nRTO ANALYSIS FROM SQLITE:")
print(result)

conn.close()