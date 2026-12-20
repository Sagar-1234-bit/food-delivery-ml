# Food Delivery ETA and Cancellation Prediction

Capstone project: predicts delivery ETA (minutes) and cancellation
probability for food delivery orders.

## Parts
- Part A: EDA, data quality and leakage register (reports/)
- Part B: Ridge regression for ETA, Logistic regression for cancellation (models/)
- Part C: Model evaluation and error analysis (reports/part_c_report.md)
- Part D: Support assistant design (reports/part_d_support_assistant.md)
- Part E: FastAPI deployment with tests and Docker (reports/partE_api.md)

## Run the API
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000

Open http://127.0.0.1:8000/docs
Endpoints: GET /health, POST /predict, GET /metrics

## Example
POST /predict
{"items":3,"hour":19,"day_of_week":5,"city":"Mumbai","weather":"rain","payment_mode":"upi"}

Response: {"eta_minutes": 56.73, "cancellation_probability": 0.3899}

## Tests
python -m pytest tests -v

## Docker
docker build -t food-eta-api .
docker run -p 8000:8000 food-eta-api

## Additional reproduction commands
python scripts/run_part_b_neural.py
python scripts/run_part_e_responsible.py
python scripts/run_part_e_monitor.py
python scripts/run_part_e_drift.py
python scripts/run_part_e_gates.py

## Data dictionary
orders.csv: order_id identifier; customer_id and restaurant_id join keys; order_ts timestamp in two formats; city; items; order_value_inr; distance_km; prep_time_min; rider_load; weather; payment_mode; promo_used; delivery_time_min ETA target; cancelled cancellation target; refund_issued post-outcome leakage column.

Other files: restaurants.csv restaurant cuisine/rating/preparation; customers.csv customer behaviour; anomaly_truth.csv injected anomaly order IDs; interactions.csv separate user/restaurant ratings panel; tickets.csv synthetic support ticket text and labels; help_center.json synthetic policies; golden_set.json retrieval questions and expected policy IDs.

The generator uses seed 2026 unchanged; all project scripts use seed 42. Part D uses a deterministic TF-IDF/cosine retrieval and keyword-triage fallback, because no hosted model or key is required and ChromaDB/model download is not assumed. Docker uses a slim Python image.

## Layout
- data/: unchanged generator and generated datasets/splits
- src/: reusable cleaning and feature engineering
- scripts/: reproducible Part A-E entry points
- models/: fitted pipelines and neural checkpoint
- reports/: generated Markdown results
- app/, guardrails/, mlops/: API, policy controls and operations
