# Import libraries for data handling and similarity calculation
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# Load the cleaned orders data from Part A
df = pd.read_csv("outputs/part_a/orders_clean.csv")

# Build a customer-restaurant matrix of order counts
matrix = df.pivot_table(index="customer_id", columns="restaurant_id",
                        values="order_id", aggfunc="count", fill_value=0)
print("Customers:", matrix.shape[0], "Restaurants:", matrix.shape[1])

# Calculate similarity between every pair of customers
similarity = cosine_similarity(matrix)
sim_df = pd.DataFrame(similarity, index=matrix.index, columns=matrix.index)

# Recommend restaurants liked by similar customers
def recommend(customer_id, top_n=5):
    # Fall back to popular restaurants for unknown customers
    if customer_id not in matrix.index:
        return df["restaurant_id"].value_counts().head(top_n).index.tolist()
    # Take the 20 most similar customers
    similar_users = sim_df[customer_id].sort_values(ascending=False).iloc[1:21]
    # Score restaurants by how much similar customers ordered from them
    scores = matrix.loc[similar_users.index].T.dot(similar_users)
    # Remove restaurants the customer has already ordered from
    already = matrix.loc[customer_id]
    scores = scores[already == 0]
    return scores.sort_values(ascending=False).head(top_n).index.tolist()

# Generate recommendations for five sample customers
sample = matrix.index[:5]
rows = []
for cid in sample:
    recs = recommend(cid)
    ordered = matrix.loc[cid][matrix.loc[cid] > 0].index.tolist()
    print(f"Customer {cid} ordered from: {ordered[:5]}")
    print(f"Customer {cid} recommended: {recs}\n")
    rows.append({"customer_id": cid, "recommended_restaurants": ",".join(map(str, recs))})

# Save recommendations for the report
Path("outputs/part_c").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv("outputs/part_c/recommendations.csv", index=False)
print("Saved to outputs/part_c/recommendations.csv")