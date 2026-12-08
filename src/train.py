import pandas as pd
import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load processed dataset
df = pd.read_csv("data/processed/rto_features.csv")

# Convert date and sort orders
df["order_date"] = pd.to_datetime(df["order_date"])
df = df.sort_values("order_date").reset_index(drop=True)

# Select input features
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

# Create model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000))
])

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
print("\nTIME-BASED MODEL EVALUATION")
print("---------------------------")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/rto_model.pkl")

print("\nTime-based model saved successfully!")