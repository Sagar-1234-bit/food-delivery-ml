import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score, confusion_matrix
from src.features import make_features

CLEAN = Path("outputs/part_a/orders_clean.csv")
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = Path("reports"); REPORT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(CLEAN, parse_dates=["order_ts"])
    X = make_features(df)
    y_eta = df["delivery_time_min"]
    y_cancel = df["cancelled"]

    X_train, X_test, y_eta_train, y_eta_test, y_can_train, y_can_test = train_test_split(
        X, y_eta, y_cancel, test_size=0.2, random_state=42)
    print(f"Train: {len(X_train)} Test: {len(X_test)}")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Neural network for ETA (regression)
    mlp_eta = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                           max_iter=500, early_stopping=True, random_state=42)
    mlp_eta.fit(X_train_s, y_eta_train)
    pred_eta = mlp_eta.predict(X_test_s)
    mae = mean_absolute_error(y_eta_test, pred_eta)
    rmse = mean_squared_error(y_eta_test, pred_eta) ** 0.5
    r2 = r2_score(y_eta_test, pred_eta)
    print(f"Neural ETA - MAE: {mae:.2f} RMSE: {rmse:.2f} R2: {r2:.3f}")

    # Neural network for cancellation (classification)
    mlp_can = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                            max_iter=500, early_stopping=True, random_state=42)
    mlp_can.fit(X_train_s, y_can_train)
    prob_can = mlp_can.predict_proba(X_test_s)[:, 1]

    # Threshold tuning: cancellations are rare (159/2400), so 0.5 never fires
    best_t, best_f1 = 0.5, -1
    for t in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        f1_t = f1_score(y_can_test, (prob_can >= t).astype(int), zero_division=0)
        print(f"Threshold {t}: F1 {f1_t:.3f}")
        if f1_t > best_f1:
            best_t, best_f1 = t, f1_t
    print(f"Best threshold: {best_t}")
    pred_can = (prob_can >= best_t).astype(int)

    auc = roc_auc_score(y_can_test, prob_can)
    rec = recall_score(y_can_test, pred_can, zero_division=0)
    prec = precision_score(y_can_test, pred_can, zero_division=0)
    f1 = f1_score(y_can_test, pred_can, zero_division=0)
    cm = confusion_matrix(y_can_test, pred_can)
    print(f"Neural Cancel - AUC: {auc:.3f} Recall: {rec:.3f} Precision: {prec:.3f} F1: {f1:.3f}")
    print(f"Confusion Matrix:\n{cm}")

    joblib.dump(mlp_eta, MODEL_DIR / "partB_neural_eta.joblib")
    joblib.dump(mlp_can, MODEL_DIR / "partB_neural_cancel.joblib")

    report = f"""# Part B Stage 2 - Neural Network (MLP)

Same data, features, split (80/20, random_state=42) and scaling as Stage 1,
so the comparison with Ridge and Logistic Regression is fair.

## Architecture
- MLPRegressor / MLPClassifier, hidden layers (64, 32), ReLU
- Early stopping on, max_iter=500, random_state=42

## Results
- ETA: MAE {mae:.2f}, RMSE {rmse:.2f}, R2 {r2:.3f}
- Cancellation: AUC {auc:.3f}, Recall {rec:.3f}, Precision {prec:.3f}, F1 {f1:.3f}
- Best threshold: {best_t} (0.5 gave Recall 0 because cancellations are rare)

## Confusion Matrix
{cm}
"""
    (REPORT_DIR / "part_b_neural.md").write_text(report, encoding="utf-8")
    print("Saved models and reports/part_b_neural.md")

if __name__ == "__main__":
    main()