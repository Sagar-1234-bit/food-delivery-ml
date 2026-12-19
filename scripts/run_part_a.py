# Allow imports from the project root folder
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Import libraries and the cleaning function
import pandas as pd
from src.cleaning import clean_orders

# Define the raw data path and output folder
RAW_PATH = Path("data/orders.csv")
OUT_DIR = Path("outputs/part_a")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load, clean, and save the orders data
def main():
    # Load the raw orders data
    df_raw = pd.read_csv(RAW_PATH)
    print(f"Raw Rows: {len(df_raw)}")
    # Clean the data using the cleaning module
    df_clean = clean_orders(df_raw)
    print(f"Cleaned Rows: {len(df_clean)}")
    print("All Checks Passed")
    # Save the cleaned data for later parts
    df_clean.to_csv(OUT_DIR / "orders_clean.csv", index=False)
    print(f"Saved -> {OUT_DIR / 'orders_clean.csv'}")

# Run the script only when executed directly
if __name__ == "__main__":
    main()