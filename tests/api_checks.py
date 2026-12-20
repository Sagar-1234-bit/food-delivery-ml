import sys; sys.path.insert(0, '.')
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_predict():
    r = client.post("/predict", json={"city": "Delhi", "distance_km": 5, "peak_hour": 1})
    assert r.status_code == 200 and "eta_min" in r.json()

if __name__ == "__main__":
    test_health(); test_predict(); print("All API checks passed")

