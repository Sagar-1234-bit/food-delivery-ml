import pandas as pd
from pathlib import Path

CLEAN = Path("outputs/part_a/orders_clean.csv")
REPORT_DIR = Path("reports"); REPORT_DIR.mkdir(parents=True, exist_ok=True)

def group_check(df, col):
    g = df.groupby(col).agg(
        orders=("order_id", "count"),
        cancel_rate=("cancelled", "mean"),
        refund_rate=("refund_issued", "mean"),
        avg_delivery=("delivery_time_min", "mean"),
    ).round(4)
    ratio = g["cancel_rate"].max() / max(g["cancel_rate"].min(), 1e-9)
    print(f"\n=== {col} ===")
    print(g)
    print(f"Cancel rate disparity ratio (max/min): {ratio:.2f}")
    return g, ratio

def main():
    df = pd.read_csv(CLEAN, parse_dates=["order_ts"])
    print(f"Total orders: {len(df)}")
    print(f"Overall cancel rate: {df['cancelled'].mean():.4f}")

    city_g, city_ratio = group_check(df, "city")
    pay_g, pay_ratio = group_check(df, "payment_mode")
    promo_g, promo_ratio = group_check(df, "promo_used")

    lines = []
    lines.append("# Part E - Responsible AI / Fairness Check\n")
    lines.append(f"Total orders: {len(df)}, overall cancel rate: {df['cancelled'].mean():.4f}\n")
    for name, g, ratio in [("City", city_g, city_ratio),
                           ("Payment mode", pay_g, pay_ratio),
                           ("Promo used", promo_g, promo_ratio)]:
        lines.append(f"## {name}\n")
        lines.append(g.to_markdown())
        lines.append(f"\nCancel rate disparity ratio (max/min): {ratio:.2f}")
        if ratio > 1.25:
            lines.append("Flag: disparity above 1.25, this group needs monitoring.\n")
        else:
            lines.append("OK: disparity within 1.25, no strong bias signal.\n")

    lines.append("## Conclusion")
    lines.append("No customer group should be treated worse by the model. "
                 "City and payment mode are checked because a model can quietly "
                 "learn to penalise one group. Any group crossing the 1.25 "
                 "disparity flag will be reviewed before deployment.")

    (REPORT_DIR / "part_e_responsible.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved reports/part_e_responsible.md")

if __name__ == "__main__":
    main()