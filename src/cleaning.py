# Import libraries for data cleaning
import pandas as pd
import numpy as np

# Clean raw orders and return a tidy DataFrame
def clean_orders(df):
    # Work on a copy so the raw data stays unchanged
    df = df.copy()
    # Remove exact duplicate rows
    df = df.drop_duplicates()
    # Standardise city names: trim, fix spacing, title case, rename Bangalore
    df["city"] = df["city"].astype(str).str.strip()
    df["city"] = df["city"].str.replace(r"\s+", " ", regex=True)
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    # Convert placeholder weather values to missing
    df["weather"] = df["weather"].replace({"?": np.nan, "Unknown": np.nan, "unknown": np.nan, "": np.nan})
    # Parse order timestamp, invalid values become NaT
    df["order_ts"] = pd.to_datetime(df["order_ts"], errors="coerce")
    # Remove INR text and convert order value to numeric
    df["order_value_inr"] = df["order_value_inr"].astype(str).str.replace("INR", "", regex=False)
    df["order_value_inr"] = pd.to_numeric(df["order_value_inr"], errors="coerce")
    # Drop impossible zero or negative times, keep missing values
    df = df[(df["prep_time_min"] > 0) | df["prep_time_min"].isna()]
    df = df[(df["delivery_time_min"] > 0) | df["delivery_time_min"].isna()]
    # Reset index after filtering rows
    return df.reset_index(drop=True)