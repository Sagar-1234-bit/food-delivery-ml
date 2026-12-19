import pandas as pd
from pathlib import Path

base = Path("outputs/part_c")
k = pd.read_csv(base / "k_table.csv")
pca = pd.read_csv(base / "pca_variance.csv")
seg = pd.read_csv(base / "segment_summary.csv")
anom = pd.read_csv(base / "anomaly_methods.csv")
cont = pd.read_csv(base / "contamination_table.csv")
recm = pd.read_csv(base / "recommender_metrics.csv")
rec = pd.read_csv(base / "recommendations.csv")

report = f"""# Part C Report

## 1. Customer Segmentation

### Choosing K
{k.to_markdown(index=False)}

K = 3 was chosen because it has the highest silhouette score (0.7057)
and inertia drops sharply from 3587.35 at K = 2 to 900.38 at K = 3,
after which the decrease becomes much smaller (elbow point).

### Segment Profiles
{seg.to_markdown(index=False)}

- Segment 0 (338 customers, 18.8%): Premium Late-Night. Highest avg order
  value (647.43) and highest late-night share (0.40).
- Segment 1 (842 customers, 46.8%): Occasional Low-Spend. Fewest monthly
  orders (3.06) and lowest avg order value (280.57).
- Segment 2 (620 customers, 34.4%): Frequent Promo-Driven. Most monthly
  orders (9.01) and highest promo share (0.45).

### PCA Explained Variance
{pca.to_markdown(index=False)}

The first two components explain 93.87% of the variance, so the
segmentation structure is mostly two-dimensional.

## 2. Anomaly Detection

{anom.to_markdown(index=False)}

ZScore>3 performed best with F1 = 0.1845 and recall = 1.0, catching all
126 true anomalies, though precision is low (0.1016) because it flags
1240 orders. IsolationForest and LOF had much lower recall.

### Contamination Table (IsolationForest)
{cont.to_markdown(index=False)}

As contamination increases from 0.01 to 0.10, recall rises from 0.0397
to 0.7143 and F1 improves to 0.1318, showing the true anomaly rate is
higher than 1%.

## 3. Recommender System

{recm.to_markdown(index=False)}

The user-item matrix has 2996 users, 80 items and 91.78% sparsity.
Item-based collaborative filtering RMSE (1.2812) is worse than the
global-mean baseline (1.1751), likely because high sparsity gives few
co-rated items for reliable similarity estimates.

### Top-5 Recommendations
{rec.to_markdown(index=False)}
"""
Path("reports/part_c_report.md").write_text(report)
print("Part C Report Saved")