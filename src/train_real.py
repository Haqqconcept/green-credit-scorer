import pandas as pd, numpy as np, joblib, json, os
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
import shap

df = pd.read_parquet("data/processed/msme_real.parquet")
df["is_nigeria"] = (df["iso3"] == "NGA").astype(int)
df["log_employees"] = np.log1p(df["employees"])

# green components are deliberately NOT features of Model A (avoids reverse causality)
FEATURES = ["log_employees", "firm_age", "export_share", "audited", "quality_cert",
            "has_website", "multi_establishment", "women_share", "outages_per_month",
            "outage_loss_pct", "generator", "gen_share", "energy_cost_share",
            "electricity_obstacle", "is_nigeria"]

X, y = df[FEATURES], df["excluded"].astype(int)
medians = X.median()

def make():
    return XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                         eval_metric="auc", random_state=42)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
m = make().fit(Xtr, ytr)
holdout_auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
cv = cross_val_score(make(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                     scoring="roc_auc")
print(f"Holdout AUC: {holdout_auc:.3f} | 5-fold CV AUC: {cv.mean():.3f} +/- {cv.std():.3f}")

final = make().fit(X, y)
p_excl = final.predict_proba(X)[:, 1]

green_cut = float(df["green_score"].quantile(0.70))
df["green_high"] = (df["green_score"] >= green_cut).astype(int)
df["q1"] = ((df["excluded"] == 1) & (df["green_high"] == 1)).astype(int)
q1 = df["q1"].mean()
print(f"Q1 (excluded + top-30% green) share: {q1:.1%}  (~{int(df['q1'].sum())} of {len(df)} firms)")
print(df.groupby("country")["q1"].mean().round(3).to_string())

sv = shap.TreeExplainer(final).shap_values(X)
imp = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
print("\nTop drivers of exclusion:\n", imp.head(8).to_string(index=False))

os.makedirs("artifacts", exist_ok=True)
imp.to_csv("artifacts/shap_importance.csv", index=False)
joblib.dump({"model": final, "features": FEATURES, "medians": medians.to_dict(),
             "green_cut": green_cut}, "artifacts/model_access_real.joblib")
json.dump({"holdout_auc": round(holdout_auc, 3), "cv_auc": round(cv.mean(), 3),
           "cv_std": round(cv.std(), 3), "q1_share": round(q1, 3),
           "n_firms": int(len(df)), "n_test": int(len(yte))},
          open("artifacts/metrics_real.json", "w"), indent=2)
print("\nSaved artifacts/model_access_real.joblib, shap_importance.csv, metrics_real.json")