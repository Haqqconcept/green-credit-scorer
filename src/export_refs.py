import pandas as pd, numpy as np, joblib, json
df = pd.read_parquet("data/processed/msme_real.parquet")
cut = joblib.load("artifacts/model_access_real.joblib")["green_cut"]
df["green_high"] = (df.green_score >= cut).astype(int)
df["q1"] = ((df.excluded == 1) & (df.green_high == 1)).astype(int)
s = df.groupby(["iso3", "country"]).agg(
    firms=("excluded", "size"), exclusion_rate=("excluded", "mean"),
    avg_green=("green_score", "mean"), q1_share=("q1", "mean"),
    avg_outage_loss_pct=("outage_loss_pct", "mean"),
    solar_share=("solar", "mean"), generator_share=("generator", "mean")).reset_index()
s.to_parquet("data/processed/country_summary_real.parquet", index=False)
json.dump({"cost_pctiles": np.nanpercentile(df.energy_cost_share, np.arange(101)).tolist()},
          open("artifacts/refs.json", "w"))
print(s.round(3).to_string(index=False))