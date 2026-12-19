# Part C Report

## 1. Customer Segmentation

### Choosing K
|   k |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |   3587.04 |       0.5319 |
|   3 |    900.64 |       0.7057 |
|   4 |    811.79 |       0.4637 |
|   5 |    741.75 |       0.2998 |
|   6 |    702.15 |       0.2892 |
|   7 |    667.21 |       0.2832 |

K = 3 was chosen because it has the highest silhouette score (0.7057)
and inertia drops sharply from 3587.35 at K = 2 to 900.38 at K = 3,
after which the decrease becomes much smaller (elbow point).

### Segment Profiles
|   segment |   count |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |   share_pct |
|----------:|--------:|-----------------:|----------------------:|--------------:|-------------------:|------------:|
|         0 |     338 |             5.08 |                647.27 |          0.15 |               0.4  |        18.8 |
|         1 |     842 |             3.06 |                280.62 |          0.1  |               0.05 |        46.8 |
|         2 |     620 |             9.01 |                421.31 |          0.45 |               0.1  |        34.4 |

- Segment 0 (338 customers, 18.8%): Premium Late-Night. Highest avg order
  value (647.43) and highest late-night share (0.40).
- Segment 1 (842 customers, 46.8%): Occasional Low-Spend. Fewest monthly
  orders (3.06) and lowest avg order value (280.57).
- Segment 2 (620 customers, 34.4%): Frequent Promo-Driven. Most monthly
  orders (9.01) and highest promo share (0.45).

### PCA Explained Variance
|   component |   explained_variance_ratio |   cumulative |
|------------:|---------------------------:|-------------:|
|           1 |                     0.5341 |       0.5341 |
|           2 |                     0.4046 |       0.9387 |
|           3 |                     0.0337 |       0.9724 |
|           4 |                     0.0276 |       1      |

The first two components explain 93.87% of the variance, so the
segmentation structure is mostly two-dimensional.

## 2. Anomaly Detection

| method          |   flagged |   precision |   recall |     f1 |
|:----------------|----------:|------------:|---------:|-------:|
| IsolationForest |       620 |      0.0419 |   0.2063 | 0.0697 |
| LOF             |       620 |      0.0177 |   0.0873 | 0.0295 |
| ZScore>3        |      1240 |      0.1016 |   1      | 0.1845 |

ZScore>3 performed best with F1 = 0.1845 and recall = 1.0, catching all
126 true anomalies, though precision is low (0.1016) because it flags
1240 orders. IsolationForest and LOF had much lower recall.

### Contamination Table (IsolationForest)
|   contamination |   flagged |   precision |   recall |     f1 |
|----------------:|----------:|------------:|---------:|-------:|
|            0.01 |       124 |      0.0403 |   0.0397 | 0.04   |
|            0.05 |       620 |      0.0419 |   0.2063 | 0.0697 |
|            0.1  |      1240 |      0.0726 |   0.7143 | 0.1318 |

As contamination increases from 0.01 to 0.10, recall rises from 0.0397
to 0.7143 and F1 improves to 0.1318, showing the true anomaly rate is
higher than 1%.

## 3. Recommender System

|   sparsity |   global_mean_rmse |   item_based_rmse |
|-----------:|-------------------:|------------------:|
|     0.9178 |             1.1751 |            1.2812 |

The user-item matrix has 2996 users, 80 items and 91.78% sparsity.
Item-based collaborative filtering RMSE (1.2812) is worse than the
global-mean baseline (1.1751), likely because high sparsity gives few
co-rated items for reliable similarity estimates.

### Top-5 Recommendations
|   user |   rank |   item |   predicted_rating |
|-------:|-------:|-------:|-------------------:|
|      1 |      1 |      1 |              2     |
|      1 |      2 |      2 |              2     |
|      1 |      3 |      3 |              2     |
|      1 |      4 |      4 |              2     |
|      1 |      5 |      5 |              2     |
|      2 |      1 |     10 |              3.411 |
|      2 |      2 |     44 |              3.361 |
|      2 |      3 |     35 |              3.343 |
|      2 |      4 |     46 |              3.325 |
|      2 |      5 |     41 |              3.318 |
|      3 |      1 |     72 |              3.035 |
|      3 |      2 |     46 |              3.021 |
|      3 |      3 |     65 |              2.995 |
|      3 |      4 |     44 |              2.973 |
|      3 |      5 |     17 |              2.968 |
