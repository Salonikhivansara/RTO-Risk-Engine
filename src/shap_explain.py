
from pathlib import Path

import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "lightgbm_model.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "rto_features.csv"
REPORTS_DIR = BASE_DIR / "reports"

# Training features in the correct order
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

# Load model and data
print("Loading LightGBM model...")
model = joblib.load(MODEL_PATH)

print("Loading processed dataset...")
df = pd.read_csv(DATA_PATH)

# Select model features
X = df[features]

# Use a reproducible sample
X_sample = X.sample(
    n=min(500, len(X)),
    random_state=42
)

print("Calculating SHAP values...")

# Explain LightGBM predictions
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

# Create reports folder
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# SHAP summary chart
shap.plots.beeswarm(
    shap_values,
    show=False
)

plt.tight_layout()
plt.savefig(
    REPORTS_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# SHAP feature importance chart
shap.plots.bar(
    shap_values,
    show=False
)

plt.tight_layout()
plt.savefig(
    REPORTS_DIR / "shap_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSHAP ANALYSIS COMPLETED!")
print("Reports saved:")
print(REPORTS_DIR / "shap_summary.png")
print(REPORTS_DIR / "shap_importance.png")