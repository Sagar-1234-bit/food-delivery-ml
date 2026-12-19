# Import libraries to inspect every data file
import pandas as pd
import json
from pathlib import Path

# List all CSV files in the data folder
for path in sorted(Path("data").glob("*.csv")):
    # Load each CSV and print its shape and columns
    df = pd.read_csv(path, nrows=5)
    full = pd.read_csv(path)
    print("\n===", path.name, full.shape)
    print(list(df.columns))
    print(df.head(2).to_string())

# List all JSON files in the data folder
for path in sorted(Path("data").glob("*.json")):
    # Load each JSON and print its type and size
    data = json.loads(path.read_text(encoding="utf-8"))
    print("\n===", path.name, type(data), len(data))
    print(str(data)[:500])