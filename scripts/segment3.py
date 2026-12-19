import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("data/customers.csv")
features = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(df[features].fillna(df[features].median()))
df["segment"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X)

df.to_csv("outputs/part_c/customer_segments.csv", index=False)
summary = df.groupby("segment")[features].mean().round(2)
summary.insert(0, "count", df["segment"].value_counts().sort_index())
summary["share_pct"] = (summary["count"] / len(df) * 100).round(1)
summary.reset_index().to_csv("outputs/part_c/segment_summary.csv", index=False)
print(summary.to_string())
print("Segments Saved")