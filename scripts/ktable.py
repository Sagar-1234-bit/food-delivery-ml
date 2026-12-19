import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

df = pd.read_csv("data/customers.csv")
features = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(df[features].fillna(df[features].median()))

rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    rows.append({"k": k, "inertia": round(km.inertia_, 2),
                 "silhouette": round(silhouette_score(X, km.labels_), 4)})
ktable = pd.DataFrame(rows)
ktable.to_csv("outputs/part_c/k_table.csv", index=False)
print(ktable.to_string(index=False))

pca = PCA().fit(X)
pca_df = pd.DataFrame({"component": range(1, len(features) + 1),
                       "explained_variance_ratio": pca.explained_variance_ratio_.round(4)})
pca_df["cumulative"] = pca_df["explained_variance_ratio"].cumsum().round(4)
pca_df.to_csv("outputs/part_c/pca_variance.csv", index=False)
print(pca_df.to_string(index=False))
print("K Table Saved")
