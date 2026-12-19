# Import libraries for graphs
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load cleaned data and create plots folder
df = pd.read_csv("outputs/part_a/orders_clean.csv")
out = Path("outputs/plots")
out.mkdir(parents=True, exist_ok=True)

# Graph 1: Orders by city
df["city"].value_counts().plot(kind="bar", color="steelblue")
plt.title("Orders by City")
plt.xlabel("City")
plt.ylabel("Orders")
plt.tight_layout()
plt.savefig(out / "part_a_orders_by_city.png", dpi=150)
plt.close()

# Graph 2: Cancellation rate by weather
(df.groupby("weather")["cancelled"].mean() * 100).plot(kind="bar", color="tomato")
plt.title("Cancellation Rate by Weather (%)")
plt.xlabel("Weather")
plt.ylabel("Cancellation %")
plt.tight_layout()
plt.savefig(out / "part_a_cancellation_by_weather.png", dpi=150)
plt.close()

print("Graphs Saved")