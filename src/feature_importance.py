
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# Load trained LightGBM model
model = joblib.load("models/lightgbm_model.pkl")

# Feature names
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

# Get feature importance
importance = model.feature_importances_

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
os.makedirs("reports", exist_ok=True)

# Save results
importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# Create chart
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("LightGBM Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig("reports/feature_importance.png")

plt.show()

print("\nFeature importance report saved successfully!")
