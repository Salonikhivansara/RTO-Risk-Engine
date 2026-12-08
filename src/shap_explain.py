
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
import os

# Load LightGBM model
model = joblib.load("models/lightgbm_model.pkl")

# Load processed data
df = pd.read_csv("data/processed/rto_features.csv")

# Select the same features used during training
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

# Use a sample to keep SHAP calculation manageable
X_sample = X.sample(n=500, random_state=42)

# Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Save SHAP summary chart
plt.figure()
shap.plots.beeswarm(shap_values, show=False)
plt.tight_layout()
plt.savefig("reports/shap_summary.png", bbox_inches="tight")
plt.close()

# Save SHAP feature importance chart
plt.figure()
shap.plots.bar(shap_values, show=False)
plt.tight_layout()
plt.savefig("reports/shap_importance.png", bbox_inches="tight")
plt.close()

print("SHAP ANALYSIS COMPLETED!")
print("Reports saved:")
print("reports/shap_summary.png")
print("reports/shap_importance.png")
