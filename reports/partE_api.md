# Part E - API Deployment

## Endpoints
- GET /health - returns {"status": "ok", "models_loaded": true}
- POST /predict - input: items, hour, day_of_week, city, weather, payment_mode
- GET /metrics - total requests, errors, average latency in ms

## Example request
{"items":3,"hour":19,"day_of_week":5,"city":"Mumbai","weather":"rain","payment_mode":"upi"}

## Example response (200)
{"eta_minutes": 56.73, "cancellation_probability": 0.3899, "latency_ms": 10.2}

## Validation
Pydantic checks ranges (hour 0-23, day_of_week 0-6, items >= 1).
Invalid input returns HTTP 422 instead of crashing.

## Monitoring and logging
Every prediction is logged with ETA, cancellation probability and latency.
GET /metrics showed 3 requests, 0 errors, avg latency about 3.4 ms.

## Tests
python -m pytest tests -v  ->  4 passed
(health, valid predict, invalid hour gives 422, metrics)

## Run locally
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
Open http://127.0.0.1:8000/docs

## Docker
docker build -t food-eta-api .
docker run -p 8000:8000 food-eta-api
