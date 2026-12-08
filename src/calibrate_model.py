
import pandas as pd
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report
)

# Load processed data
df = pd.read_csv("data/processed/rto_features.csv")

df["order_date"] = pd.to_datetime(df["order_date"])
df = df.sort_values("order_date").reset_index(drop=True)

# Select features (exclude rto_probability to prevent leakage)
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

# Time-based train/test split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Base Logistic Regression model
base_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000))
])

# Calibrate using chronological cross-validation
calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=TimeSeriesSplit(n_splits=3)
)

# Train calibrated model
calibrated_model.fit(X_train, y_train)

# Predict on future test data
predictions = calibrated_model.predict(X_test)
probabilities = calibrated_model.predict_proba(X_test)[:, 1]

# Evaluate
print("\nCALIBRATED MODEL EVALUATION")
print("---------------------------")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print(
    "Brier Score:",
    round(brier_score_loss(y_test, probabilities), 4)
)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save calibrated model
os.makedirs("models", exist_ok=True)

joblib.dump(
    calibrated_model,
    "models/calibrated_rto_model.pkl"
)

print("\nCalibrated model saved successfully!")
