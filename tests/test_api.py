
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "Running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_score():
    response = client.post(
        "/score",
        json={
            "order_value": 2500,
            "customer_past_orders": 0,
            "address_quality_score": 2,
            "order_month": 12,
            "order_day": 5,
            "order_weekday": 4,
            "payment_method": "COD"
        }
    )

    assert response.status_code == 200
    assert "rto_risk_percent" in response.json()
    assert "recommended_action" in response.json()


def test_invalid_order():
    response = client.post(
        "/score",
        json={
            "order_value": -100,
            "customer_past_orders": 0,
            "address_quality_score": 2,
            "order_month": 12,
            "order_day": 5,
            "order_weekday": 4,
            "payment_method": "COD"
        }
    )

    assert response.status_code == 422

