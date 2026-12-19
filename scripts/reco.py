import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/interactions.csv")
print("Columns:", list(df.columns))
user_col = [c for c in df.columns if "customer" in c.lower() or "user" in c.lower()][0]
item_col = [c for c in df.columns if c != user_col and ("restaurant" in c.lower() or "item" in c.lower() or "food" in c.lower() or "dish" in c.lower())][0]
rating_col = [c for c in df.columns if "rating" in c.lower() or "score" in c.lower()][0]
print("Using:", user_col, item_col, rating_col)

matrix = df.pivot_table(index=user_col, columns=item_col, values=rating_col, aggfunc="mean")
sparsity = 1 - matrix.notna().sum().sum() / matrix.size
print(f"Users: {matrix.shape[0]} Items: {matrix.shape[1]} Sparsity: {sparsity:.4f}")

test = df.sample(frac=0.2, random_state=42)
train = df.drop(test.index)
global_mean = train[rating_col].mean()
rmse_global = np.sqrt(((test[rating_col] - global_mean) ** 2).mean())

train_matrix = train.pivot_table(index=user_col, columns=item_col, values=rating_col, aggfunc="mean")
filled = train_matrix.fillna(0)
sim = cosine_similarity(filled.T)
sim_df = pd.DataFrame(sim, index=train_matrix.columns, columns=train_matrix.columns)

def predict(user, item):
    if user not in train_matrix.index or item not in train_matrix.columns:
        return global_mean
    rated = train_matrix.loc[user].dropna()
    common = rated.index.intersection(sim_df.columns)
    weights = sim_df.loc[item, common]
    if weights.abs().sum() == 0:
        return global_mean
    return float((weights * rated[common]).sum() / weights.abs().sum())

preds = [predict(r[user_col], r[item_col]) for _, r in test.iterrows()]
rmse_item = np.sqrt(((test[rating_col].values - np.array(preds)) ** 2).mean())
print(f"Global Mean RMSE: {rmse_global:.4f}")
print(f"Item-Based RMSE: {rmse_item:.4f}")

rows = []
for user in [1, 2, 3]:
    if user not in matrix.index:
        continue
    seen = set(matrix.loc[user].dropna().index)
    scores = {item: predict(user, item) for item in matrix.columns if item not in seen}
    top5 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]
    for rank, (item, score) in enumerate(top5, 1):
        rows.append({"user": user, "rank": rank, "item": item, "predicted_rating": round(score, 3)})
    print("User", user, "Top5:", top5)

pd.DataFrame(rows).to_csv("outputs/part_c/recommendations.csv", index=False)
pd.DataFrame([{"sparsity": round(sparsity, 4), "global_mean_rmse": round(rmse_global, 4),
               "item_based_rmse": round(rmse_item, 4)}]).to_csv("outputs/part_c/recommender_metrics.csv", index=False)
print("Recommender Saved")