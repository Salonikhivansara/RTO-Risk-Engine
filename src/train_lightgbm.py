
import pandas as pd
import os
import joblib

from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load processed dataset
df = pd.read_csv("data/processed/rto_features.csv")

# Convert date and sort data
df["order_date"] = pd.to_datetime(df["order_date"])
df = df.sort_values("order_date").reset_index(drop=True)

# Select model features (exclude rto_probability to prevent leakage)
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

X = df[features]
y = df["is_rto"]

# Time-based 80/20 split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training date range:")
print(df["order_date"].iloc[0], "to",
      df["order_date"].iloc[split_index - 1])

print("\nTesting date range:")
print(df["order_date"].iloc[split_index], "to",
      df["order_date"].iloc[-1])

# Create LightGBM model
model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=31,
    random_state=42,
    verbosity=-1
)

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
print("\nLIGHTGBM MODEL EVALUATION")
print("-------------------------")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/lightgbm_model.pkl")

print("\nLightGBM model saved successfully!")

