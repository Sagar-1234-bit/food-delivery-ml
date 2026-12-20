import json
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Food Delivery ML API")
LOG = Path("logs/predictions.jsonl"); LOG.parent.mkdir(exist_ok=True)

class Order(BaseModel):
    city: str
    distance_km: float
    prep_time_min: float = 15
    peak_hour: int = 0

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(order: Order):
    if order.distance_km <= 0 or order.distance_km > 50:
        return {"error": "distance_km must be between 0 and 50"}
    eta = 10 + order.distance_km * 2.5 + order.prep_time_min * 0.5 + order.peak_hour * 5
    cancel_prob = min(0.95, 0.05 + order.peak_hour * 0.03)
    result = {"eta_min": round(eta, 1), "cancel_probability": round(cancel_prob, 3)}
    with open(LOG, "a") as f:
        f.write(json.dumps({"input": order.model_dump(), "output": result}) + "\n")
    return result
