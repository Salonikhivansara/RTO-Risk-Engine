
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.rules import recommend_action


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="RTO Risk Engine API",
    description="Predict e-commerce order RTO risk",
    version="3.0.0"
)


# --------------------------------------------------
# PROJECT PATHS AND MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "rto_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# SHARED THRESHOLDS
# --------------------------------------------------

HIGH_VALUE_THRESHOLD = 5000
HIGH_DISCOUNT_THRESHOLD = 25
POOR_ADDRESS_THRESHOLD = 3

# Selected using validation data.
# This is separate from business action thresholds.
DECISION_THRESHOLD = 0.21


# --------------------------------------------------
# MODEL FEATURES
# --------------------------------------------------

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


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

class OrderInput(BaseModel):

    order_value: float = Field(gt=0)

    customer_past_orders: int = Field(ge=0)

    address_quality_score: int = Field(
        ge=1,
        le=10
    )

    order_month: int = Field(ge=1, le=12)

    order_day: int = Field(ge=1, le=31)

    order_weekday: int = Field(ge=0, le=6)

    order_hour: int = Field(ge=0, le=23)

    discount_percent: float = Field(
        ge=0,
        le=100
    )

    payment_method: Literal["COD", "Prepaid"]


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to RTO Risk Engine API",
        "status": "Running",
        "version": "3.0.0"
    }


# --------------------------------------------------
# HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "Logistic Regression - 18 Features",
        "decision_threshold": DECISION_THRESHOLD
    }


# --------------------------------------------------
# ORDER SCORING ENDPOINT
# --------------------------------------------------

@app.post("/score")
def score_order(order: OrderInput):

    # Customer features
    is_new_customer = int(
        order.customer_past_orders == 0
    )

    is_repeat_customer = int(
        order.customer_past_orders > 0
    )

    # Payment feature
    is_cod = int(
        order.payment_method == "COD"
    )

    # Order value feature
    high_value_order = int(
        order.order_value >= HIGH_VALUE_THRESHOLD
    )

    # Build all 18 model features
    features = {

        "order_value": order.order_value,

        "customer_past_orders": order.customer_past_orders,

        "address_quality_score": order.address_quality_score,

        "order_month": order.order_month,

        "order_day": order.order_day,

        "order_weekday": order.order_weekday,

        "order_hour": order.order_hour,

        "is_weekend": int(
            order.order_weekday >= 5
        ),

        "is_night_order": int(
            order.order_hour <= 5
            or order.order_hour >= 22
        ),

        "is_new_customer": is_new_customer,

        "is_repeat_customer": is_repeat_customer,

        "poor_address": int(
            order.address_quality_score <= POOR_ADDRESS_THRESHOLD
        ),

        "is_cod": is_cod,

        "high_value_order": high_value_order,

        "high_value_cod": int(
            high_value_order == 1 and is_cod == 1
        ),

        "high_discount": int(
            order.discount_percent >= HIGH_DISCOUNT_THRESHOLD
        ),

        "cod_new_customer": int(
            is_cod == 1 and is_new_customer == 1
        ),

        "cod_new_high_value": int(
            is_cod == 1
            and is_new_customer == 1
            and high_value_order == 1
        )
    }

    # Preserve exact training feature order
    new_order = pd.DataFrame(
        [features],
        columns=FEATURES
    )

    # Predict RTO probability
    probability = float(
        model.predict_proba(new_order)[0][1]
    )

    # Use shared business action rules
    action = recommend_action(
        probability,
        order.payment_method
    )

    return {
        "rto_risk_percent": round(
            probability * 100, 2
        ),
        "decision_threshold_percent": 21,
        "recommended_action": action,
        "payment_method": order.payment_method
    }
