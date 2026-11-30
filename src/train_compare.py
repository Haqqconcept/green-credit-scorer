import pandas as pd, numpy as np, warnings
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

df = pd.read_parquet("data/processed/msme_real.parquet")
df["is_nigeria"] = (df["iso3"] == "NGA").astype(int)
df["log_employees"] = np.log1p(df["employees"])
FEATURES = ["log_employees", "firm_age", "export_share", "audited", "quality_cert",
            "has_website", "multi_establishment", "women_share", "outages_per_month",
            "outage_loss_pct", "generator", "gen_share", "energy_cost_share",
            "electricity_obstacle", "is_nigeria"]
X, y = df[FEATURES], df["excluded"].astype(int)

models = {
    "Logistic Regression (simple)": lambda: make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)),
    "ExtraTrees": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, random_state=42, n_jobs=-1)),
    "XGBoost (deployed)": lambda: XGBClassifier(
        n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=3, eval_metric="auc", random_state=42),
}
try:
    from lightgbm import LGBMClassifier
    models["LightGBM"] = lambda: LGBMClassifier(
        n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, min_child_samples=10, random_state=42, verbose=-1)
except ImportError:
    print("LightGBM not installed, skipping")
try:
    from catboost import CatBoostClassifier
    models["CatBoost"] = lambda: CatBoostClassifier(
        iterations=300, depth=4, learning_rate=0.05, random_seed=42, verbose=0)
except ImportError:
    print("CatBoost not installed, skipping")

skf = StratifiedKFold(5, shuffle=True, random_state=42)   # same folds as train_real.py
scores = {name: [] for name in models}
scores["Ensemble (average of all)"] = []

for fold, (tr, te) in enumerate(skf.split(X, y), 1):
    preds = []
    for name, make in models.items():
        m = make().fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        preds.append(p)
        scores[name].append(roc_auc_score(y.iloc[te], p))
    scores["Ensemble (average of all)"].append(roc_auc_score(y.iloc[te], np.mean(preds, axis=0)))
    print("fold", fold, "done")

res = pd.DataFrame([{"model": k, "cv_auc": np.mean(v), "std": np.std(v)} for k, v in scores.items()])
res = res.sort_values("cv_auc", ascending=False).round(4).reset_index(drop=True)
res.to_csv("artifacts/model_comparison.csv", index=False)
print("\n", res.to_string(index=False))

single = res[~res.model.str.startswith("Ensemble")]
best_single = single.iloc[0]
xgb = float(res.loc[res.model == "XGBoost (deployed)", "cv_auc"].iloc[0])
ens = float(res.loc[res.model.str.startswith("Ensemble"), "cv_auc"].iloc[0])
print(f"\nBest single model: {best_single.model} ({best_single.cv_auc:.3f}); vs XGBoost: {best_single.cv_auc - xgb:+.3f}")
print(f"Ensemble vs best single: {ens - best_single.cv_auc:+.3f}")
print("Rule: differences under about 0.01 are within fold-to-fold noise.")