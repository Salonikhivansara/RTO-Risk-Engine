
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def sample_order(payment_method="COD"):
    return {
        "order_value": 2500,
        "customer_past_orders": 0,
        "address_quality_score": 2,
        "order_month": 12,
        "order_day": 5,
        "order_weekday": 4,
        "order_hour": 21,
        "discount_percent": 10,
        "payment_method": payment_method,
    }


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "Running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["decision_threshold"] == 0.21
    assert data["model"] == "Logistic Regression - 18 Features"


def test_score():
    response = client.post("/score", json=sample_order())

    assert response.status_code == 200
    data = response.json()

    assert "rto_risk_percent" in data
    assert "decision_threshold_percent" in data
    assert "recommended_action" in data
    assert data["payment_method"] == "COD"
    assert data["decision_threshold_percent"] == 21
    assert 0 <= data["rto_risk_percent"] <= 100


def test_prepaid_order():
    response = client.post(
        "/score",
        json=sample_order("Prepaid")
    )

    assert response.status_code == 200
    assert response.json()["payment_method"] == "Prepaid"
    assert response.json()["recommended_action"] != "BLOCK_COD"


def test_invalid_order():
    order = sample_order()
    order["order_value"] = -100

    response = client.post("/score", json=order)

    assert response.status_code == 422


def test_invalid_order_hour():
    order = sample_order()
    order["order_hour"] = 25

    response = client.post("/score", json=order)

    assert response.status_code == 422


def test_invalid_payment_method():
    order = sample_order()
    order["payment_method"] = "Unknown"

    response = client.post("/score", json=order)

    assert response.status_code == 422
