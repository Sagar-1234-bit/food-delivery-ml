from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
VALID = {"items":3,"hour":19,"day_of_week":5,"city":"Mumbai",
         "weather":"rain","payment_mode":"upi"}

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_valid():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert r.json()["eta_minutes"] > 0
    assert 0 <= r.json()["cancellation_probability"] <= 1

def test_predict_invalid_hour():
    r = client.post("/predict", json=dict(VALID, hour=25))
    assert r.status_code == 422

def test_metrics():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "requests" in r.json()