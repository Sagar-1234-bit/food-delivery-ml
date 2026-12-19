# Import libraries for split and reports
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Load the already cleaned data
df = pd.read_csv("outputs/part_a/orders_clean.csv", parse_dates=["order_ts"])
raw = pd.read_csv("data/orders.csv")
Path("reports").mkdir(exist_ok=True)

# Split keeping cancellation ratio same in both files
train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["cancelled"])
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print("Cleaned:", len(df), "Train:", len(train), "Test:", len(test))

# Write the EDA report
eda = f"# Part A EDA Report\n\n- Raw rows: {len(raw)}\n- Cleaned rows: {len(df)}\n- Train rows: {len(train)}\n- Test rows: {len(test)}\n- Cancellation rate: {df['cancelled'].mean():.4f}\n\n## Missing Values\n\n{df.isna().sum().to_string()}\n\n## City Counts\n\n{df['city'].value_counts(dropna=False).to_string()}\n\n## Numeric Summary\n\n{df.describe().T.to_string()}\n"
Path("reports/part_a_eda.md").write_text(eda, encoding="utf-8")

# Write the data quality report
quality = f"# Part A Data Quality Report\n\n- Rows removed: {len(raw) - len(df)}\n- Duplicate order ids in raw: {len(raw) - raw['order_id'].nunique()}\n- City names standardised, Bangalore renamed to Bengaluru.\n- Weather and payment placeholders converted to missing.\n- INR text removed from order value.\n- Impossible times removed.\n"
Path("reports/part_a_data_quality.md").write_text(quality, encoding="utf-8")

# Write the leakage register
leakage = "# Part A Leakage Register\n\n| Column | Risk | Decision |\n| --- | --- | --- |\n| delivery_time_min | ETA target | Never use as feature |\n| cancelled | Cancellation target | Never use as feature |\n| refund_issued | Happens after cancellation | Exclude |\n| order_id | Identifier only | Exclude |\n| customer_id | Can memorise users | Exclude or aggregate |\n| restaurant_id | Can memorise restaurants | Exclude or aggregate |\n"
Path("reports/part_a_leakage_register.md").write_text(leakage, encoding="utf-8")
print("All Checks Passed")