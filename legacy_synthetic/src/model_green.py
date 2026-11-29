import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

GREEN_FEATURES = [
    "energy_intensity",
    "c11",
    "c9a",
    "green_practices",
    "a6a",
]


def compute_green_score(df: pd.DataFrame) -> pd.Series:
    out = df.copy()

    # 1. Sector-normalized energy efficiency (lower energy_intensity per sales = higher efficiency)
    sector_intensity_rank = out.groupby("sector")["energy_intensity"].rank(pct=True)
    energy_eff_score = (1.0 - sector_intensity_rank) * 100.0

    # 2. Clean/solar transition readiness (high outage loss + generator share signals strong solar ROI)
    outage_norm = np.clip(out["c9a"] / 25.0, 0.0, 1.0) * 100.0
    gen_norm = np.clip(out["c11"] / 80.0, 0.0, 1.0) * 100.0
    transition_score = 0.5 * outage_norm + 0.5 * gen_norm

    # 3. Environmental practices score (0..3 -> 0..100)
    practices_score = np.clip(out["green_practices"] / 3.0, 0.0, 1.0) * 100.0

    green_score = (
        0.45 * energy_eff_score
        + 0.35 * transition_score
        + 0.20 * practices_score
    )
    return np.clip(green_score, 0.0, 100.0).round(1)


def train_green_model(df: pd.DataFrame, artifacts_dir: str = "artifacts"):
    scores = compute_green_score(df)
    X = df[GREEN_FEATURES].copy()

    surrogate = RandomForestRegressor(
        n_estimators=150,
        max_depth=6,
        random_state=42,
    )
    surrogate.fit(X, scores)

    explainer = shap.TreeExplainer(surrogate)

    joblib.dump(
        {"surrogate": surrogate, "explainer": explainer, "features": GREEN_FEATURES},
        f"{artifacts_dir}/model_green.joblib",
    )
    return scores, surrogate, explainer


def score_green_single(row_df: pd.DataFrame, bundle: dict):
    X_row = row_df[bundle["features"]].copy()
    pred_score = float(np.clip(bundle["surrogate"].predict(X_row)[0], 0.0, 100.0))
    shap_vals = bundle["explainer"].shap_values(X_row)[0]

    drivers = sorted(
        zip(bundle["features"], shap_vals),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:3]
    return round(pred_score, 1), drivers