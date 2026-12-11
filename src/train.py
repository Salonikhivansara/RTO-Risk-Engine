
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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
MODEL_PATH = "models/rto_model.pkl"
REPORT_PATH = "reports/model_evaluation.json"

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
    "high_discount",
    "cod_new_customer",
    "cod_new_high_value"
]

TARGET = "is_rto"

# =====================================================
# 2. LOAD AND VALIDATE DATA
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
    raise ValueError(
        "Missing values found in training data."
    )

if "rto_probability" in df.columns:
    raise ValueError(
        "Target leakage column found!"
    )

# =====================================================
# 3. CHRONOLOGICAL 70 / 10 / 20 SPLIT
# =====================================================

total_rows = len(df)

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.80)

train_df = df.iloc[:train_end].copy()
validation_df = df.iloc[train_end:validation_end].copy()
test_df = df.iloc[validation_end:].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_validation = validation_df[FEATURES]
y_validation = validation_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("\nCHRONOLOGICAL DATA SPLIT")
print("------------------------")

for name, part in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    print(f"\n{name} orders: {len(part)}")

    print(
        f"{name} period:",
        part["order_date"].min(),
        "to",
        part["order_date"].max()
    )

    print(
        f"{name} RTO rate:",
        round(part[TARGET].mean() * 100, 2),
        "%"
    )

print("\nNumber of model features:", len(FEATURES))
print("Features:", FEATURES)

# =====================================================
# 4. BUILD MODEL
# =====================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    )
])

# =====================================================
# 5. TRAIN MODEL
# =====================================================

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

# =====================================================
# 6. VALIDATION PREDICTIONS
# =====================================================

validation_probabilities = model.predict_proba(
    X_validation
)[:, 1]

# =====================================================
# 7. FIND BEST F1 THRESHOLD
# =====================================================

threshold_results = []

thresholds = np.arange(0.05, 0.51, 0.01)

for threshold in thresholds:

    validation_predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    threshold_results.append({
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    })

best_result = max(
    threshold_results,
    key=lambda result: result["f1"]
)

best_threshold = best_result["threshold"]

print("\nTHRESHOLD SELECTION")
print("-------------------")

print(f"Selected threshold: {best_threshold:.2f}")

print(
    f"Validation precision: "
    f"{best_result['precision'] * 100:.2f}%"
)

print(
    f"Validation recall: "
    f"{best_result['recall'] * 100:.2f}%"
)

print(
    f"Validation F1: {best_result['f1']:.4f}"
)

print("\nVALIDATION THRESHOLD COMPARISON")
print("--------------------------------")

for result in threshold_results:
    if round(result["threshold"], 2) in [
        0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50
    ]:
        print(
            f"Threshold: {result['threshold']:.2f} | "
            f"Precision: {result['precision'] * 100:.2f}% | "
            f"Recall: {result['recall'] * 100:.2f}% | "
            f"F1: {result['f1']:.4f}"
        )

# =====================================================
# 8. FINAL TEST EVALUATION
# =====================================================

print("\nFINAL TEST EVALUATION")
print("---------------------")

test_probabilities = model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

pr_auc = average_precision_score(
    y_test,
    test_probabilities
)

brier = brier_score_loss(
    y_test,
    test_probabilities
)

print(f"Selected threshold: {best_threshold:.2f}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"RTO Precision: {precision * 100:.2f}%")
print(f"RTO Recall: {recall * 100:.2f}%")
print(f"F1 Score: {f1:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")
print(f"Brier Score: {brier:.4f}")

print("\nCLASSIFICATION REPORT")
print("---------------------")

print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# =====================================================
# 9. TOP-DECILE ANALYSIS
# =====================================================

results = pd.DataFrame({
    "actual_rto": y_test.values,
    "predicted_risk": test_probabilities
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

print("\nTOP-DECILE ANALYSIS")
print("-------------------")

print(
    f"Overall RTO Rate: "
    f"{overall_rto_rate * 100:.2f}%"
)

print(
    f"Top 10% RTO Rate: "
    f"{top_decile_rto_rate * 100:.2f}%"
)

print(f"Top-Decile Lift: {top_decile_lift:.2f}x")

print(
    f"Top-Decile RTO Capture: "
    f"{top_decile_capture * 100:.2f}%"
)

# =====================================================
# 10. SAVE MODEL AND METRICS
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(model, MODEL_PATH)

metrics = {
    "model": "Logistic Regression",
    "features": FEATURES,
    "split_method": "Chronological 70/10/20",
    "training_orders": int(len(train_df)),
    "validation_orders": int(len(validation_df)),
    "testing_orders": int(len(test_df)),
    "selected_threshold": round(float(best_threshold), 4),
    "validation_precision": round(
        best_result["precision"], 4
    ),
    "validation_recall": round(
        best_result["recall"], 4
    ),
    "validation_f1": round(
        best_result["f1"], 4
    ),
    "test_accuracy": round(float(accuracy), 4),
    "test_precision": round(float(precision), 4),
    "test_recall": round(float(recall), 4),
    "test_f1": round(float(f1), 4),
    "test_pr_auc": round(float(pr_auc), 4),
    "test_brier_score": round(float(brier), 4),
    "overall_rto_rate": round(float(overall_rto_rate), 4),
    "top_decile_rto_rate": round(
        float(top_decile_rto_rate), 4
    ),
    "top_decile_lift": round(
        float(top_decile_lift), 4
    ),
    "top_decile_capture": round(
        float(top_decile_capture), 4
    )
}

with open(REPORT_PATH, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nMODEL SAVED:", MODEL_PATH)
print("METRICS SAVED:", REPORT_PATH)
print("\nTraining completed successfully!")
