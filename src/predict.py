import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/rto_model.pkl")

# Create a sample order
new_order = pd.DataFrame([{
    "order_value": 2500,
    "customer_past_orders": 0,
    "address_quality_score": 2,
    "order_month": 12,
    "order_day": 5,
    "order_weekday": 5,
    "is_new_customer": 1,
    "poor_address": 1,
    "is_cod": 1
}])

# Predict RTO probability
probability = model.predict_proba(new_order)[0][1]

# Display result
print("RTO PREDICTION RESULT")
print("---------------------")
print("RTO Risk:", round(probability * 100, 2), "%")

if probability >= 0.60:
    print("Recommended Action: BLOCK COD")
elif probability >= 0.40:
    print("Recommended Action: PUSH PREPAID")
elif probability >= 0.25:
    print("Recommended Action: WHATSAPP CONFIRM")
else:
    print("Recommended Action: SHIP")