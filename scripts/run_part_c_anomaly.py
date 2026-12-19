# Import libraries for data handling and anomaly detection
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest

# Load the cleaned orders data from Part A
df = pd.read_csv("outputs/part_a/orders_clean.csv")

# Numeric columns checked for unusual values
cols = ["order_value_inr", "distance_km", "prep_time_min", "delivery_time_min", "items"]
data = df[cols].apply(pd.to_numeric, errors="coerce")
data = data.fillna(data.median())

# Method 1: IQR flags values far above or below the normal range
iqr_flag = pd.Series(False, index=df.index)
for col in cols:
    q1 = data[col].quantile(0.25)
    q3 = data[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    print(f"{col}: normal range {lower:.1f} to {upper:.1f}")
    iqr_flag = iqr_flag | (data[col] < lower) | (data[col] > upper)

# Method 2: Isolation Forest flags the most isolated 2 percent of orders
model = IsolationForest(contamination=0.02, random_state=42)
iso_flag = model.fit_predict(data) == -1

# Store flags from both methods
df["anomaly_iqr"] = iqr_flag
df["anomaly_iso"] = iso_flag
df["anomaly_both"] = iqr_flag & iso_flag

print("\nTotal orders:", len(df))
print("IQR anomalies:", iqr_flag.sum())
print("Isolation Forest anomalies:", iso_flag.sum())
print("Both methods agree:", df["anomaly_both"].sum())

# Show the largest confirmed anomalies
anomalies = df[df["anomaly_both"]].sort_values("order_value_inr", ascending=False)
print("\nTop 5 anomalous orders:")
print(anomalies[["order_id", "customer_id"] + cols].head().to_string())

# Save confirmed anomalies for the report
Path("outputs/part_c").mkdir(parents=True, exist_ok=True)
anomalies.to_csv("outputs/part_c/anomalies.csv", index=False)
print("\nSaved to outputs/part_c/anomalies.csv")