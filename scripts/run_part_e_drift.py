import pandas as pd
import numpy as np
from pathlib import Path

CLEAN = Path("outputs/part_a/orders_clean.csv")
REPORT_DIR = Path("reports"); REPORT_DIR.mkdir(parents=True, exist_ok=True)

def psi(expected, actual, buckets=10):
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    e_perc = np.histogram(expected, breakpoints)[0] / len(expected)
    a_perc = np.histogram(actual, breakpoints)[0] / len(actual)
    e_perc = np.clip(e_perc, 0.0001, None)
    a_perc = np.clip(a_perc, 0.0001, None)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))

def main():
    df = pd.read_csv(CLEAN, parse_dates=["order_ts"]).sort_values("order_ts")
    mid = len(df) // 2
    old, new = df.iloc[:mid], df.iloc[mid:]
    print(f"Old period: {old['order_ts'].min()} to {old['order_ts'].max()} ({len(old)} orders)")
    print(f"New period: {new['order_ts'].min()} to {new['order_ts'].max()} ({len(new)} orders)\n")

    numeric = ["order_value_inr", "delivery_time_min", "distance_km", "items_count"]
    numeric = [c for c in numeric if c in df.columns]
    rows = []
    for col in numeric:
        score = psi(old[col].dropna(), new[col].dropna())
        status = "DRIFT" if score > 0.2 else ("WATCH" if score > 0.1 else "STABLE")
        rows.append((col, round(old[col].mean(), 2), round(new[col].mean(), 2), round(score, 4), status))
        print(f"{col}: old mean {old[col].mean():.2f}, new mean {new[col].mean():.2f}, PSI {score:.4f} -> {status}")

    print("\nCancel rate old:", round(old["cancelled"].mean(), 4),
          "new:", round(new["cancelled"].mean(), 4))

    for col in ["city", "payment_mode"]:
        print(f"\n{col} share old:\n", old[col].value_counts(normalize=True).round(3).to_string())
        print(f"{col} share new:\n", new[col].value_counts(normalize=True).round(3).to_string())

    lines = ["# Part E - Data Drift Check\n",
             "First half of orders vs second half. PSI below 0.1 = stable, "
             "0.1 to 0.2 = watch, above 0.2 = drift.\n"]
    for col, om, nm, score, status in rows:
        lines.append(f"- {col}: old mean {om}, new mean {nm}, PSI {score} -> {status}")
    lines.append(f"\nCancel rate old {old['cancelled'].mean():.4f}, new {new['cancelled'].mean():.4f}")
    lines.append("\nIf drift is detected, the model must be retrained on recent data.")
    (REPORT_DIR / "part_e_drift.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved reports/part_e_drift.md")

if __name__ == "__main__":
    main()