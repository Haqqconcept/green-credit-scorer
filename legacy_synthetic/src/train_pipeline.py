import os
import pandas as pd
from make_dataset import generate_msme_dataset
from model_access import train_access_model
from model_green import train_green_model

os.makedirs("artifacts", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

parquet_path = "data/processed/msme_clean.parquet"
if os.path.exists(parquet_path):
    df = pd.read_parquet(parquet_path)
else:
    df, _ = generate_msme_dataset()

_, _, auc = train_access_model(df, "artifacts")
scores, _, _ = train_green_model(df, "artifacts")
df["green_score"] = scores
df.to_parquet(parquet_path, index=False)

q1_share = ((df["financially_excluded"] == 1) & (df["green_score"] >= 60.0)).mean() * 100
print(f"Model A ROC-AUC: {auc:.3f} | Q1 (Excluded + Green) share: {q1_share:.1f}%")
print("Saved artifacts to artifacts/")