# Helper functions for loading and saving data
"""Helper functions for loading and saving data."""

# Import libraries for CSV handling and file paths
import pandas as pd
from pathlib import Path

# Load a CSV file from the given path
def load_csv(path):
    """Load a CSV file into a DataFrame."""
    # Read the CSV and return it as a DataFrame
    return pd.read_csv(Path(path))

# Save a DataFrame to the given path
def save_csv(df, path):
    """Save a DataFrame to a CSV file."""
    # Convert the path text into a Path object
    p = Path(path)
    # Create the output folder if it does not exist
    p.parent.mkdir(parents=True, exist_ok=True)
    # Save without the row index
    df.to_csv(p, index=False)
    # Confirm where the file was saved
    print(f"Saved -> {p}")