
import os

import joblib
import pandas as pd

from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(
    title="RTO Risk Engine API",
    description="Predict e-commerce order RTO risk",
    version="2.0.0"
)


# Load calibrated model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "..", "models", "calibrated_rto_model.pkl"
)

model = joblib.load(MODEL_PATH)


# Model decision threshold selected on validation data
DECISION_THRESHOLD = 0.22


# Input validation
class OrderInput(BaseModel):

    order_value: float = Field(gt=0)
    customer_past_orders: int = Field(ge=0)
    address_quality_score: int = Field(ge=1, le=10)

    order_month: int = Field(ge=1, le=12)
    order_day: int = Field(ge=1, le=31)
    order_weekday: int = Field(ge=0, le=6)
    order_hour: int = Field(ge=0, le=23)

    discount_percent: float = Field(ge=0, le=100)

    payment_method: Literal["COD", "Prepaid"]


def recommend_action(risk, payment_method):

    payment = payment_method.upper()

    if payment != "COD":
        if risk >= 0.60:
            return "WHATSAPP_CONFIRM"
        return "SHIP"

    if risk >= 0.60:
        return "BLOCK_COD"
    elif risk >= 0.40:
        return "PUSH_PREPAID"
    elif risk >= DECISION_THRESHOLD:
        return "WHATSAPP_CONFIRM"
    else:
        return "SHIP"


@app.get("/")
def home():

    return {
        "message": "Welcome to RTO Risk Engine API",
        "status": "Running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "Calibrated Logistic Regression",
        "decision_threshold": DECISION_THRESHOLD
    }


@app.post("/score")
def score_order(order: OrderInput):

    # Calculate features exactly as in features.py
    features = {
        "order_value": order.order_value,
        "customer_past_orders": order.customer_past_orders,
        "address_quality_score": order.address_quality_score,
        "order_month": order.order_month,
        "order_day": order.order_day,
        "order_weekday": order.order_weekday,
        "order_hour": order.order_hour,

        "is_weekend": int(order.order_weekday >= 5),

        "is_night_order": int(
            order.order_hour <= 5 or order.order_hour >= 22
        ),

        "is_new_customer": int(
            order.customer_past_orders == 0
        ),

        "is_repeat_customer": int(
            order.customer_past_orders > 0
        ),

        "poor_address": int(
            order.address_quality_score <= 3
        ),

        "is_cod": int(
            order.payment_method == "COD"
        ),

        "high_value_order": int(
            order.order_value >= 3000
        ),

        "high_value_cod": int(
            order.order_value >= 3000
            and order.payment_method == "COD"
        ),

        "high_discount": int(
            order.discount_percent >= 25
        )
    }

    feature_order = [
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

    new_order = pd.DataFrame(
        [features],
        columns=feature_order
    )

    probability = float(
        model.predict_proba(new_order)[0][1]
    )

    action = recommend_action(
        probability,
        order.payment_method
    )

    return {
        "rto_risk_percent": round(probability * 100, 2),
        "decision_threshold_percent": 22,
        "recommended_action": action,
        "payment_method": order.payment_method
    }
