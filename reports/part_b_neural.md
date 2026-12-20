# Part B Stage 2 - Neural Network (MLP)

Same data, features, split (80/20, random_state=42) and scaling as Stage 1,
so the comparison with Ridge and Logistic Regression is fair.

## Architecture
- MLPRegressor / MLPClassifier, hidden layers (64, 32), ReLU
- Early stopping on, max_iter=500, random_state=42

## Results
- ETA: MAE 11.03, RMSE 14.13, R2 0.081
- Cancellation: AUC 0.550, Recall 0.459, Precision 0.074, F1 0.128
- Best threshold: 0.1 (0.5 gave Recall 0 because cancellations are rare)

## Confusion Matrix
[[1330  911]
 [  86   73]]

## Comparison with Stage 1
- ETA: Ridge MAE 11.00, R2 0.094 vs MLP MAE 11.03, R2 0.081
- Cancellation: Logistic AUC 0.646, F1 0.179 vs MLP AUC 0.550, F1 0.128
- Recall is similar (0.447 vs 0.459) but MLP raises 911 false alarms against 562 for Logistic Regression.

## Conclusion
The neural network did not beat the simpler models. The features are mostly numeric and the signal is weak (R2 below 0.1), so there is little non-linear pattern for the MLP to learn, and it overfits the rare cancellation class. I will keep Ridge and Logistic Regression as the final models because they are simpler, faster and more accurate here.
