
import pandas as pd
import joblib

from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field


# Create FastAPI application
app = FastAPI(
    title="RTO Risk Engine API",
    description="Predict e-commerce order RTO risk",
    version="1.0.0"
)


# Load calibrated model
model = joblib.load("models/calibrated_rto_model.pkl")


# Define order input fields
class OrderInput(BaseModel):

    order_value: float = Field(gt=0)
    customer_past_orders: int = Field(ge=0)
    address_quality_score: int = Field(ge=1, le=10)
    order_month: int = Field(ge=1, le=12)
    order_day: int = Field(ge=1, le=31)
    order_weekday: int = Field(ge=0, le=6)

    payment_method: Literal["COD", "Prepaid"]


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to RTO Risk Engine API",
        "status": "Running"
    }


# Health check endpoint
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "Calibrated Logistic Regression"
    }


# RTO prediction endpoint
@app.post("/score")
def score_order(order: OrderInput):

    # Create model features
    new_order = pd.DataFrame([{
        "order_value": order.order_value,
        "customer_past_orders": order.customer_past_orders,
        "address_quality_score": order.address_quality_score,
        "order_month": order.order_month,
        "order_day": order.order_day,
        "order_weekday": order.order_weekday,
        "is_new_customer": int(order.customer_past_orders == 0),
        "poor_address": int(order.address_quality_score <= 3),
        "is_cod": int(order.payment_method == "COD")
    }])

    # Predict RTO probability
    probability = model.predict_proba(new_order)[0][1]

    # Decide recommended action
    if probability >= 0.60:
        action = "BLOCK COD"

    elif probability >= 0.40:
        action = "PUSH PREPAID"

    elif probability >= 0.25:
        action = "WHATSAPP CONFIRM"

    else:
        action = "SHIP"

    return {
        "rto_risk_percent": round(float(probability * 100), 2),
        "recommended_action": action
    }
