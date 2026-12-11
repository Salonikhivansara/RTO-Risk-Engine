
import joblib
import pandas as pd

from rules import recommend_action


MODEL_PATH = "models/calibrated_rto_model.pkl"
DECISION_THRESHOLD = 0.22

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


def predict_order(order):
    model = joblib.load(MODEL_PATH)

    input_data = pd.DataFrame([order])[FEATURES]

    probability = float(model.predict_proba(input_data)[0][1])

    action = recommend_action(
        probability,
        order["payment_method"],
    )

    return probability, action


if __name__ == "__main__":
    sample_order = {
        "order_value": 2500,
        "customer_past_orders": 0,
        "address_quality_score": 2,
        "order_month": 12,
        "order_day": 10,
        "order_weekday": 3,
        "order_hour": 21,
        "is_weekend": 0,
        "is_night_order": 1,
        "is_new_customer": 1,
        "is_repeat_customer": 0,
        "poor_address": 1,
        "is_cod": 1,
        "high_value_order": 1,
        "high_value_cod": 1,
        "high_discount": 0,
        "payment_method": "COD",
    }

    risk, action = predict_order(sample_order)

    print("\nRTO RISK PREDICTION")
    print("-------------------")
    print(f"RTO Risk Probability: {risk:.2%}")
    print(f"Decision Threshold: {DECISION_THRESHOLD:.0%}")
    print(f"Recommended Action: {action}")
