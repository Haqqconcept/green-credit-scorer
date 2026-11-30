import pandas as pd, numpy as np

df = pd.read_parquet("data/processed/msme_real.parquet")
df["excluded"] = df["excluded"].astype(float)

def lab(col, mapping, cats):
    return pd.Categorical(df[col].map(mapping), categories=cats, ordered=True)

df["size_band"] = pd.cut(df["employees"], [0, 9, 19, 99, 1e9], labels=["<10", "10-19", "20-99", "100+"])
df["audit_grp"] = lab("audited", {0.0: "Not audited", 1.0: "Audited"}, ["Not audited", "Audited"])
df["gen_grp"] = lab("generator", {0.0: "No generator", 1.0: "Owns generator"}, ["No generator", "Owns generator"])
df["solar_grp"] = lab("solar", {0.0: "No solar", 1.0: "Uses solar"}, ["No solar", "Uses solar"])
df["outage_band"] = pd.cut(df["outage_loss_pct"], [-0.1, 0, 5, 10, 100], labels=["None", "0-5%", "5-10%", ">10%"])
df["green_band"] = pd.cut(df["green_score"], [-0.1, 25, 50, 75, 100.1], labels=["0-25", "25-50", "50-75", "75-100"])

charts = {
    "Share excluded, by firm size (employees)": "size_band",
    "Share excluded, by audit status": "audit_grp",
    "Share excluded, by generator ownership": "gen_grp",
    "Share excluded, by sales lost to outages": "outage_band",
    "Share excluded, by solar use": "solar_grp",
    "Share excluded, by green readiness score": "green_band",
}
rows = []
for title, col in charts.items():
    cats = list(df[col].cat.categories)
    for (g, c), d in df.groupby([col, "country"], observed=True):
        if len(d) >= 20:                      # hide tiny groups
            rows.append(dict(chart=title, group=str(g), country=c,
                             value=d["excluded"].mean(), n=len(d), order=cats.index(g)))

practices = [("Solar panels", "solar"), ("Energy management", "energy_mgmt"),
             ("CO2 monitoring", "co2_monitor"), ("Owns a generator", "generator")]
for i, (lab_, col) in enumerate(practices):
    for c, d in df.groupby("country"):
        s = d[col].dropna()
        rows.append(dict(chart="Share of firms using each practice", group=lab_, country=c,
                         value=s.mean(), n=len(s), order=i))

out = pd.DataFrame(rows).round(4)
out.to_csv("artifacts/eda_summary.csv", index=False)
print(out.to_string(index=False))