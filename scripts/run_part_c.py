# Import libraries for data handling and clustering
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load the cleaned orders data from Part A
df = pd.read_csv("outputs/part_a/orders_clean.csv", parse_dates=["order_ts"])
max_date = df["order_ts"].max()

# Aggregate orders to one row per customer
cust = df.groupby("customer_id").agg(
    frequency=("order_id", "count"),              # Number of orders placed
    total_spend=("order_value_inr", "sum"),       # Total amount spent
    avg_order_value=("order_value_inr", "mean"),  # Average order value
    avg_items=("items", "mean"),                  # Average items per order
    promo_rate=("promo_used", "mean"),            # Share of orders with promo
    cancel_rate=("cancelled", "mean"),            # Share of cancelled orders
    last_order=("order_ts", "max"),               # Date of last order
).reset_index()

# Calculate days since the last order
cust["recency_days"] = (max_date - cust["last_order"]).dt.days
cust = cust.drop(columns=["last_order"])

print("Total customers:", len(cust))
print(cust.head())

# Features used for clustering
features = ["frequency", "total_spend", "avg_order_value", "avg_items", "promo_rate", "cancel_rate", "recency_days"]

# Convert to numeric and fill missing values with the median
cust[features] = cust[features].apply(pd.to_numeric, errors="coerce")
print("Missing values:\n", cust[features].isna().sum())
cust[features] = cust[features].fillna(cust[features].median())

# Scale features so large values do not dominate small values
X = StandardScaler().fit_transform(cust[features])

# Compare 3, 4 and 5 clusters using silhouette score
for k in [3, 4, 5]:
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    print(f"k={k} silhouette={silhouette_score(X, labels):.3f}")

# Fit the final model with 4 segments
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cust["segment"] = kmeans.fit_predict(X)

# Summarise each segment to interpret its meaning
summary = cust.groupby("segment")[features].mean().round(2)
summary["customers"] = cust["segment"].value_counts().sort_index()
print("\nSegment summary:")
print(summary)

# Save the results for the report
Path("outputs/part_c").mkdir(parents=True, exist_ok=True)
cust.to_csv("outputs/part_c/customer_segments.csv", index=False)
summary.to_csv("outputs/part_c/segment_summary.csv")
print("\nSaved to outputs/part_c/")