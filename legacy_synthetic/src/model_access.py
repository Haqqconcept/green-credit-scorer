import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ACCESS_FEATURES = [
    "a6a",
    "l1",
    "firm_age",
    "k21",
    "female_owned",
    "exporter",
    "c6",
    "c9a",
]


def train_access_model(df: pd.DataFrame, artifacts_dir: str = "artifacts"):
    X = df[ACCESS_FEATURES].copy()
    y = df["financially_excluded"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    neg = (y_train == 0).sum()
    pos = max((y_train == 1).sum(), 1)
    scale_pos_weight = neg / pos

    model = XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, test_probs)

    explainer = shap.TreeExplainer(model)

    joblib.dump(
        {"model": model, "explainer": explainer, "features": ACCESS_FEATURES, "roc_auc": auc},
        f"{artifacts_dir}/model_access.joblib",
    )
    return model, explainer, auc


def score_access_single(row_df: pd.DataFrame, bundle: dict):
    X_row = row_df[bundle["features"]].copy()
    prob_excluded = float(bundle["model"].predict_proba(X_row)[:, 1][0])
    shap_vals = bundle["explainer"].shap_values(X_row)
    vals = shap_vals[0] if isinstance(shap_vals, np.ndarray) else np.asarray(shap_vals)[0]

    drivers = sorted(
        zip(bundle["features"], vals),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:3]
    return prob_excluded, drivers