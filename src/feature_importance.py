
from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "lightgbm_model.pkl"
REPORTS_DIR = BASE_DIR / "reports"

# Load LightGBM model
model = joblib.load(MODEL_PATH)

# All 16 training features, in the original order
features = [
    "order_value",
    "customer_past_orders",
    "address_quality_score",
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
]

# Get feature importance
importance = model.feature_importances_

if len(features) != len(importance):
    raise ValueError(
        f"Feature mismatch: {len(features)} feature names "
        f"but {len(importance)} importance values."
    )

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nLIGHTGBM FEATURE IMPORTANCE")
print("---------------------------")
print(importance_df.to_string(index=False))

# Create reports folder
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Save CSV report
importance_df.to_csv(
    REPORTS_DIR / "feature_importance.csv",
    index=False
)

# Create chart
plt.figure(figsize=(11, 7))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance (Split Count)")
plt.ylabel("Features")
plt.title("LightGBM Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    REPORTS_DIR / "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nFeature importance CSV and chart saved successfully!")
