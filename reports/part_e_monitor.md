# Part E - Model / Business Monitoring

Daily monitoring of orders, cancellation, refunds and delivery time.
Alert rules: cancel_rate > 0.10, avg_delivery > 60 min, refund_rate > 0.12.

- Total days monitored: 120
- Alert days: 39
- Overall cancel rate: 0.0653
- Overall avg delivery: 53.87 min

Full daily table saved in logs/monitor_log.csv.
If alerts repeat for 3 days, the model and operations team must review.
