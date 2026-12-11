
import json
import os

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
]


def main():
    print("\nLoading processed dataset...")

    df = pd.read_csv("data/processed/rto_features.csv")
    df["order_date"] = pd.to_datetime(df["order_date"])
    df = df.sort_values("order_date").reset_index(drop=True)

    X = df[FEATURES]
    y = df["is_rto"].astype(int)

    # Chronological split: 70% train, 10% validation, 20% test.
    train_end = int(len(df) * 0.70)
    validation_end = int(len(df) * 0.80)

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_validation = X.iloc[train_end:validation_end]
    y_validation = y.iloc[train_end:validation_end]

    X_test = X.iloc[validation_end:]
    y_test = y.iloc[validation_end:]

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("------------------------")
    print("Training orders:", len(X_train))
    print("Validation orders:", len(X_validation))
    print("Testing orders:", len(X_test))

    base_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )),
    ])

    calibrated_model = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=TimeSeriesSplit(n_splits=3),
        ensemble=True,
    )

    print("\nTraining calibrated model...")
    calibrated_model.fit(X_train, y_train)

    # Select the classification threshold using validation data only.
    validation_probabilities = calibrated_model.predict_proba(
        X_validation
    )[:, 1]

    best_threshold = 0.50
    best_f1 = -1
    best_precision = 0

    for threshold in np.arange(0.05, 0.96, 0.01):
        validation_predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_validation,
            validation_predictions,
            zero_division=0,
        )
        current_precision = precision_score(
            y_validation,
            validation_predictions,
            zero_division=0,
        )

        if (current_f1, current_precision) > (best_f1, best_precision):
            best_f1 = current_f1
            best_precision = current_precision
            best_threshold = float(round(threshold, 2))

    print("\nVALIDATION THRESHOLD")
    print("--------------------")
    print("Selected threshold:", best_threshold)
    print("Validation F1:", round(best_f1, 4))
    print("Validation precision:", round(best_precision, 4))

    # Evaluate once on the untouched final test period.
    test_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    metrics = {
        "model": "Calibrated Logistic Regression",
        "training_orders": int(len(X_train)),
        "validation_orders": int(len(X_validation)),
        "testing_orders": int(len(X_test)),
        "selected_threshold": best_threshold,
        "validation_f1": round(float(best_f1), 4),
        "test_accuracy": round(float(
            accuracy_score(y_test, test_predictions)
        ), 4),
        "test_precision": round(float(
            precision_score(y_test, test_predictions, zero_division=0)
        ), 4),
        "test_recall": round(float(
            recall_score(y_test, test_predictions, zero_division=0)
        ), 4),
        "test_f1_score": round(float(
            f1_score(y_test, test_predictions, zero_division=0)
        ), 4),
        "test_pr_auc": round(float(
            average_precision_score(y_test, test_probabilities)
        ), 4),
        "test_brier_score": round(float(
            brier_score_loss(y_test, test_probabilities)
        ), 4),
        "test_rto_rate": round(float(y_test.mean()), 4),
    }

    print("\nFINAL TEST EVALUATION")
    print("---------------------")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nCLASSIFICATION REPORT")
    print("---------------------")
    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0,
    ))

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    joblib.dump(
        calibrated_model,
        "models/calibrated_rto_model.pkl",
    )

    with open(
        "reports/calibrated_model_evaluation.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nMODEL SAVED: models/calibrated_rto_model.pkl")
    print("METRICS SAVED: reports/calibrated_model_evaluation.json")
    print("\nCalibration and threshold selection completed!")


if __name__ == "__main__":
    main()
