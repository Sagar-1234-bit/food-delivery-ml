# Allow imports from the project root folder
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Import libraries for data, models, and evaluation
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, recall_score, precision_score, f1_score, confusion_matrix
import joblib
from src.features import make_features

# Define data, model, and report paths
CLEAN = Path("outputs/part_a/orders_clean.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Train and evaluate both Part B models
def main():
    # Load cleaned data and build features
    df = pd.read_csv(CLEAN, parse_dates=["order_ts"])
    X = make_features(df)
    # Targets: delivery time for ETA, cancelled flag for classification
    y_eta = df["delivery_time_min"]
    y_cancel = df["cancelled"]
    # Split into 80 percent train and 20 percent test
    X_train, X_test, y_eta_train, y_eta_test, y_can_train, y_can_test = train_test_split(X, y_eta, y_cancel, test_size=0.2, random_state=42)
    print(f"Train: {len(X_train)} Test: {len(X_test)}")
    # Scale features using train data only
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    # Train Ridge regression to predict delivery time
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_s, y_eta_train)
    pred_eta = ridge.predict(X_test_s)
    # Evaluate ETA predictions
    mae = mean_absolute_error(y_eta_test, pred_eta)
    rmse = mean_squared_error(y_eta_test, pred_eta) ** 0.5
    r2 = r2_score(y_eta_test, pred_eta)
    print(f"ETA - MAE: {mae:.2f} RMSE: {rmse:.2f} R2: {r2:.3f}")
    # Train logistic regression to predict cancellation
    logreg = LogisticRegression(class_weight="balanced", max_iter=1000)
    logreg.fit(X_train_s, y_can_train)
    pred_can = logreg.predict(X_test_s)
    prob_can = logreg.predict_proba(X_test_s)[:, 1]
    # Evaluate cancellation predictions
    auc = roc_auc_score(y_can_test, prob_can)
    rec = recall_score(y_can_test, pred_can)
    prec = precision_score(y_can_test, pred_can, zero_division=0)
    f1 = f1_score(y_can_test, pred_can, zero_division=0)
    cm = confusion_matrix(y_can_test, pred_can)
    print(f"Cancel - AUC: {auc:.3f} Recall: {rec:.3f} Precision: {prec:.3f} F1: {f1:.3f}")
    print(f"Confusion Matrix:\n{cm}")
    # Save both models and the scaler for Part D
    joblib.dump(ridge, MODEL_DIR / "partB_ridge.joblib")
    joblib.dump(logreg, MODEL_DIR / "partB_logreg.joblib")
    joblib.dump(scaler, MODEL_DIR / "partB_scaler.joblib")
    print("Models saved!")
    # Save Part B report
    report = f"""# Part B Report

    ## Cancellation Model (Logistic Regression)
    -ROC AUC: {auc:.4f}
    -F1 Score: {f1:.4f}

    ## Delivery Time Model (Ridge Regression)
    - MAE: {mae:.4f}
    - RMSE: {rmse:.4f}
    - R2 Score: {r2:.4f}
    """
    (REPORT_DIR / "part_b_report.md").write_text(report)
    print("Report Saved")

# Run the script only when executed directly
if __name__ == "__main__":
    main()
    