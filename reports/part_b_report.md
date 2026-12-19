# Part B Report

## Cancellation Model
- ROC AUC: 0.6456
- F1 Score: 0.1793

AUC above 0.5 means model is better than random guessing. F1 is low because cancelled orders are rare.

## Delivery Time Model
- MAE: 10.9985 minutes
- RMSE: 14.0255 minutes
- R2 Score: 0.0939

Average error is about 11 minutes. R2 is low because distance and preparation time are not in the dataset.