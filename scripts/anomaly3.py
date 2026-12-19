import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import precision_score, recall_score, f1_score

orders = pd.read_csv("data/orders.csv")
truth = pd.read_csv("data/anomaly_truth.csv")
id_col = truth.columns[0]
label_col = "truth_label"
df = orders.copy()
y = df[id_col].isin(truth[id_col]).astype(int)

num = df.select_dtypes(include="number").columns.tolist()
features = [c for c in num if "id" not in c.lower() and c != label_col]
X = StandardScaler().fit_transform(df[features].fillna(df[features].median()))
print("Rows:", len(df), "Anomalies in truth:", int(y.sum()), "Features:", features)

def score(name, pred):
    return {"method": name, "flagged": int(pred.sum()),
            "precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred, zero_division=0), 4),
            "f1": round(f1_score(y, pred, zero_division=0), 4)}

rows = []
pred_if = (IsolationForest(contamination=0.05, random_state=42).fit_predict(X) == -1).astype(int)
rows.append(score("IsolationForest", pred_if))
pred_lof = (LocalOutlierFactor(n_neighbors=20, contamination=0.05).fit_predict(X) == -1).astype(int)
rows.append(score("LOF", pred_lof))
pred_z = (np.abs(X) > 3).any(axis=1).astype(int)
rows.append(score("ZScore>3", pred_z))
res = pd.DataFrame(rows)
res.to_csv("outputs/part_c/anomaly_methods.csv", index=False)
print(res.to_string(index=False))

cont = []
for c in [0.01, 0.05, 0.10]:
    p = (IsolationForest(contamination=c, random_state=42).fit_predict(X) == -1).astype(int)
    cont.append({"contamination": c, **score("IsolationForest", p)})
cont_df = pd.DataFrame(cont).drop(columns="method")
cont_df.to_csv("outputs/part_c/contamination_table.csv", index=False)
print(cont_df.to_string(index=False))
df.assign(is_anomaly_pred=pred_if).to_csv("outputs/part_c/anomalies.csv", index=False)
print("Anomaly Saved")