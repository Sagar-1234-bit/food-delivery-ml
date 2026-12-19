# Import pandas for feature engineering
import pandas as pd

# Build model features from cleaned orders
def make_features(df):
    # Work on a copy so the original data stays unchanged
    df = df.copy()
    # Extract hour and day of week from the order timestamp
    df["hour"] = df["order_ts"].dt.hour
    df["day_of_week"] = df["order_ts"].dt.dayofweek
    # Fill missing categorical values with Unknown
    for col in ["city", "weather", "payment_mode", "items"]:
        df[col] = df[col].fillna("Unknown")
    # One-hot encode categorical columns, keep numeric columns as they are
    X = pd.get_dummies(df[["items", "city", "weather", "payment_mode", "hour", "day_of_week"]], drop_first=True)
    # Fill any remaining missing values with zero and return as float
    return X.fillna(0).astype(float)