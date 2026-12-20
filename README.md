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
