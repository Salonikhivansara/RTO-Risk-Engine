
import os
import json
import joblib
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    brier_score_loss,
    classification_report
)

# =====================================================
# 1. SETTINGS
# =====================================================

DATA_PATH = "data/processed/rto_features.csv"
MODEL_PATH = "models/lightgbm_model.pkl"
REPORT_PATH = "reports/lightgbm_evaluation.json"

FEATURES = [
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

TARGET = "is_rto"

# =====================================================
# 2. LOAD DATA
# =====================================================

print("\nLoading processed dataset...")

df = pd.read_csv(DATA_PATH)

df["order_date"] = pd.to_datetime(df["order_date"])

df = df.sort_values(
    ["order_date", "order_id"]
).reset_index(drop=True)

required_columns = FEATURES + [TARGET, "order_date"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in training data.")

# =====================================================
# 3. CHRONOLOGICAL TRAIN / TEST SPLIT
# =====================================================

split_date = df["order_date"].quantile(0.80)

train_df = df[
    df["order_date"] < split_date
].copy()

test_df = df[
    df["order_date"] >= split_date
].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("\nCHRONOLOGICAL DATA SPLIT")
print("------------------------")

print("Split date:", split_date)
print("Training orders:", len(train_df))
print("Testing orders:", len(test_df))

# =====================================================
# 4. BUILD LIGHTGBM MODEL
# =====================================================

model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=31,
    class_weight="balanced",
    random_state=42,
    verbosity=-1
)

# =====================================================
# 5. TRAIN MODEL
# =====================================================

print("\nTraining LightGBM...")

model.fit(X_train, y_train)

# =====================================================
# 6. PREDICTIONS
# =====================================================

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

# =====================================================
# 7. EVALUATION METRICS
# =====================================================

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

pr_auc = average_precision_score(
    y_test, probabilities
)

brier = brier_score_loss(
    y_test, probabilities
)

# =====================================================
# 8. TOP-DECILE ANALYSIS
# =====================================================

results = pd.DataFrame({
    "actual_rto": y_test.values,
    "predicted_risk": probabilities
})

top_decile_count = max(
    1,
    int(len(results) * 0.10)
)

top_decile = results.nlargest(
    top_decile_count,
    "predicted_risk"
)

overall_rto_rate = results["actual_rto"].mean()

top_decile_rto_rate = (
    top_decile["actual_rto"].mean()
)

top_decile_lift = (
    top_decile_rto_rate / overall_rto_rate
    if overall_rto_rate > 0 else 0
)

top_decile_capture = (
    top_decile["actual_rto"].sum()
    / results["actual_rto"].sum()
    if results["actual_rto"].sum() > 0 else 0
)

# =====================================================
# 9. DISPLAY RESULTS
# =====================================================

print("\nLIGHTGBM MODEL EVALUATION")
print("-------------------------")

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"RTO Precision: {precision * 100:.2f}%")
print(f"RTO Recall: {recall * 100:.2f}%")
print(f"F1 Score: {f1:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")
print(f"Brier Score: {brier:.4f}")

print("\nTOP-DECILE ANALYSIS")
print("-------------------")

print(f"Overall RTO Rate: {overall_rto_rate * 100:.2f}%")
print(f"Top 10% RTO Rate: {top_decile_rto_rate * 100:.2f}%")
print(f"Top-Decile Lift: {top_decile_lift:.2f}x")
print(f"Top-Decile RTO Capture: {top_decile_capture * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print("---------------------")
print(classification_report(y_test, predictions))

# =====================================================
# 10. SAVE MODEL AND METRICS
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(model, MODEL_PATH)

metrics = {
    "model": "LightGBM",
    "split_date": str(split_date),
    "training_orders": int(len(train_df)),
    "testing_orders": int(len(test_df)),
    "accuracy": round(float(accuracy), 4),
    "precision": round(float(precision), 4),
    "recall": round(float(recall), 4),
    "f1_score": round(float(f1), 4),
    "pr_auc": round(float(pr_auc), 4),
    "brier_score": round(float(brier), 4),
    "overall_rto_rate": round(float(overall_rto_rate), 4),
    "top_decile_rto_rate": round(float(top_decile_rto_rate), 4),
    "top_decile_lift": round(float(top_decile_lift), 4),
    "top_decile_capture": round(float(top_decile_capture), 4)
}

with open(REPORT_PATH, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nMODEL SAVED:", MODEL_PATH)
print("METRICS SAVED:", REPORT_PATH)
print("\nLightGBM training completed successfully!")
