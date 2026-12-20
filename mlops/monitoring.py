import pandas as pd
from pathlib import Path

CLEAN = Path("outputs/part_a/orders_clean.csv")
REPORT_DIR = Path("reports"); REPORT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = Path("logs"); LOG_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(CLEAN, parse_dates=["order_ts"])
    df["date"] = df["order_ts"].dt.date

    daily = df.groupby("date").agg(
        orders=("order_id", "count"),
        cancel_rate=("cancelled", "mean"),
        refund_rate=("refund_issued", "mean"),
        avg_delivery=("delivery_time_min", "mean"),
        avg_order_value=("order_value_inr", "mean"),
    ).round(4).reset_index()

    # Alert rules
    daily["alert"] = ""
    daily.loc[daily["cancel_rate"] > 0.10, "alert"] += "HIGH_CANCEL "
    daily.loc[daily["avg_delivery"] > 60, "alert"] += "SLOW_DELIVERY "
    daily.loc[daily["refund_rate"] > 0.12, "alert"] += "HIGH_REFUND "

    print(daily.to_string())
    alerts = daily[daily["alert"] != ""]
    print(f"\nTotal days: {len(daily)}, alert days: {len(alerts)}")
    print(f"Overall cancel rate: {df['cancelled'].mean():.4f}")
    print(f"Overall avg delivery: {df['delivery_time_min'].mean():.2f} min")

    daily.to_csv(LOG_DIR / "monitor_log.csv", index=False)

    report = f"""# Part E - Model / Business Monitoring

Daily monitoring of orders, cancellation, refunds and delivery time.
Alert rules: cancel_rate > 0.10, avg_delivery > 60 min, refund_rate > 0.12.

- Total days monitored: {len(daily)}
- Alert days: {len(alerts)}
- Overall cancel rate: {df['cancelled'].mean():.4f}
- Overall avg delivery: {df['delivery_time_min'].mean():.2f} min

Full daily table saved in logs/monitor_log.csv.
If alerts repeat for 3 days, the model and operations team must review.
"""
    (REPORT_DIR / "part_e_monitor.md").write_text(report, encoding="utf-8")
    print("Saved logs/monitor_log.csv and reports/part_e_monitor.md")

if __name__ == "__main__":
    main()
