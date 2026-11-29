import pandas as pd, numpy as np, os

FILES = {
    "NGA": ("Nigeria", r"data/raw/WBES_Nigeria2025_Data/Nigeria-2025-full-data.dta"),
    "KEN": ("Kenya",   r"data/raw/WBES_Kenya2025_Data/Kenya-2025-full-data.dta"),
}

def num(df, c):
    if c not in df.columns:
        print("  MISSING column:", c)
        return pd.Series(np.nan, index=df.index)
    s = pd.to_numeric(df[c], errors="coerce")
    return s.mask(s < 0)                       # WBES codes -9/-7/-8 = missing

def yes(df, c):
    s = num(df, c)
    return (s == 1).astype(float).where(s.notna())

def build(iso, country, path):
    print("\n==", country)
    df = pd.read_stata(path, convert_categoricals=False)
    for c in ["k82a", "k82b", "c6", "c10", "c43", "ge8d", "ge7"]:
        print(c, df[c].value_counts(dropna=False).to_dict() if c in df else "MISSING")

    loan, loc = yes(df, "k82a"), yes(df, "k82b")
    has_credit = ((loan.fillna(0) + loc.fillna(0)) > 0).astype(float)
    excluded = (1 - has_credit).where(~(loan.isna() & loc.isna()))

    out = pd.DataFrame(index=df.index)
    out["iso3"], out["country"] = iso, country
    out["excluded"] = excluded
    out["employees"] = num(df, "l1")
    out["firm_age"] = (2025 - num(df, "b5")).clip(lower=0)
    out["export_share"] = (num(df, "d3b").fillna(0) + num(df, "d3c").fillna(0)).clip(0, 100)
    out["audited"] = yes(df, "k21")
    out["quality_cert"] = yes(df, "b8")
    out["has_website"] = yes(df, "c22b")
    out["multi_establishment"] = yes(df, "a7")
    out["women_share"] = (num(df, "l5") / num(df, "l1")).clip(0, 1)
    out["sector"] = df["a4a"].astype(str) if "a4a" in df else "NA"

    no_outage = (num(df, "c6") == 2)
    out["outages_per_month"] = num(df, "c7").mask(no_outage, 0)
    out["outage_loss_pct"] = num(df, "c9a").mask(no_outage, 0).clip(0, 100)
    out["generator"] = yes(df, "c10")
    out["gen_share"] = num(df, "c11").mask(out["generator"] == 0, 0).clip(0, 100)
    sales = num(df, "d2")
    out["energy_cost_share"] = (num(df, "c32b") * 12 / sales).clip(0, 1)
    out["electricity_obstacle"] = num(df, "c30a")

    out["solar"] = yes(df, "c43")
    out["energy_mgmt"] = yes(df, "ge8d")
    out["co2_monitor"] = yes(df, "ge7")
    return out

data = pd.concat([build(i, *v) for i, v in FILES.items()], ignore_index=True)

# green readiness index (0-100)
low_gen = 1 - data["gen_share"].fillna(data["gen_share"].median()) / 100
low_cost = 1 - data["energy_cost_share"].rank(pct=True).fillna(0.5)
data["green_score"] = 100 * (
    0.25 * data["solar"].fillna(0) + 0.25 * data["energy_mgmt"].fillna(0)
    + 0.15 * data["co2_monitor"].fillna(0) + 0.20 * low_gen + 0.15 * low_cost
)

data = data.dropna(subset=["excluded"]).reset_index(drop=True)
data["green_high"] = (data["green_score"] >= data["green_score"].median()).astype(int)
data["q1_excluded_green"] = ((data["excluded"] == 1) & (data["green_high"] == 1)).astype(int)

os.makedirs("data/processed", exist_ok=True)
data.to_parquet("data/processed/msme_real.parquet", index=False)

summ = data.groupby(["iso3", "country"]).agg(
    firms=("excluded", "size"), exclusion_rate=("excluded", "mean"),
    avg_green=("green_score", "mean"), q1_share=("q1_excluded_green", "mean"),
    avg_outage_loss_pct=("outage_loss_pct", "mean")).reset_index()
summ.to_parquet("data/processed/country_summary_real.parquet", index=False)
print("\nSaved", data.shape)
print(summ.to_string(index=False))
print("\nmissing share per column:\n", data.isna().mean().round(2).to_string())