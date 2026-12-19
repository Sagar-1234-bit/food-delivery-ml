import time, logging
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")

FEATURES = ["items","hour","day_of_week","city_Delhi","city_Hyderabad","city_Mumbai",
 "city_Pune","weather_clear","weather_heavy_rain","weather_rain",
 "payment_mode_cod","payment_mode_upi","payment_mode_wallet"]

scaler = joblib.load("models/partB_scaler.joblib")
ridge = joblib.load("models/partB_ridge.joblib")
logreg = joblib.load("models/partB_logreg.joblib")

app = FastAPI(title="Food Delivery ETA API")
stats = {"requests": 0, "total_latency_ms": 0.0, "errors": 0}

class Order(BaseModel):
    items: int = Field(ge=1)
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    city: str = "Mumbai"
    weather: str = "rain"
    payment_mode: str = "upi"

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True}

@app.post("/predict")
def predict(order: Order):
    start = time.time()
    try:
        row = {f: 0 for f in FEATURES}
        row.update(items=order.items, hour=order.hour, day_of_week=order.day_of_week)
        for key, val in [("city", order.city), ("weather", order.weather),
                         ("payment_mode", order.payment_mode)]:
            col = f"{key}_{val}"
            if col in row:
                row[col] = 1
        X = pd.DataFrame([row], columns=FEATURES)
        Xs = scaler.transform(X)
        eta = float(ridge.predict(Xs)[0])
        cancel = float(logreg.predict_proba(Xs)[0][1])
        latency = (time.time() - start) * 1000
        stats["requests"] += 1
        stats["total_latency_ms"] += latency
        log.info("predict eta=%.2f cancel=%.3f latency_ms=%.2f", eta, cancel, latency)
        return {"eta_minutes": round(eta, 2),
                "cancellation_probability": round(cancel, 4),
                "latency_ms": round(latency, 2)}
    except Exception:
        stats["errors"] += 1
        log.exception("prediction failed")
        raise

@app.get("/metrics")
def metrics():
    n = stats["requests"]
    return {"requests": n, "errors": stats["errors"],
            "avg_latency_ms": round(stats["total_latency_ms"] / n, 2) if n else 0}