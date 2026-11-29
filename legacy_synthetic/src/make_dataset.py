import os
import numpy as np
import pandas as pd

os.makedirs("data/processed", exist_ok=True)


def generate_msme_dataset(n_per_country: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = {
        "NGA": {"name": "Nigeria", "outage_base": 0.78, "excl_base": 0.68, "w_scale": 18.0},
        "GHA": {"name": "Ghana", "outage_base": 0.52, "excl_base": 0.58, "w_scale": 6.5},
        "KEN": {"name": "Kenya", "outage_base": 0.45, "excl_base": 0.49, "w_scale": 7.0},
        "ZAF": {"name": "South Africa", "outage_base": 0.62, "excl_base": 0.36, "w_scale": 9.0},
        "EGY": {"name": "Egypt", "outage_base": 0.35, "excl_base": 0.54, "w_scale": 12.0},
    }
    sectors = ["Food & Agro-Processing", "Light Manufacturing", "Retail & Wholesale", "Services & Cold-Chain"]

    frames = []
    firm_id = 10000

    for iso3, cfg in countries.items():
        n = n_per_country
        firm_id += 10000
        ids = np.arange(firm_id, firm_id + n)

        # MSME size: 1 = Small (5-19), 2 = Medium (20-99)
        a6a = rng.choice([1, 2], size=n, p=[0.68, 0.32])
        l1 = np.where(a6a == 1, rng.integers(5, 20, size=n), rng.integers(20, 100, size=n))
        firm_age = np.clip(rng.gamma(shape=2.4, scale=4.5, size=n).round(0), 1, 45).astype(int)
        b5 = 2025 - firm_age
        sector = rng.choice(sectors, size=n, p=[0.28, 0.27, 0.25, 0.20])

        # Pre-credit firm fundamentals
        k21 = rng.binomial(1, np.where(a6a == 2, 0.52, 0.22))  # External audit (1=Yes, 0=No)
        female_owned = rng.binomial(1, 0.31, size=n)
        exporter = rng.binomial(1, np.where(a6a == 2, 0.24, 0.08))

        # Power & energy profile
        c6 = rng.binomial(1, np.clip(cfg["outage_base"] + rng.normal(0, 0.08, n), 0.05, 0.98))
        c9a = np.where(c6 == 1, np.clip(rng.gamma(2.2, 4.2, n), 0.5, 35.0), 0.0)
        c11 = np.where(c6 == 1, np.clip(rng.beta(2.2, 2.5, n) * 75.0, 0.0, 85.0), rng.uniform(0, 10, n))

        # Annual sales (d2) and energy costs (n2e = electricity, n2f = fuel)
        base_sales = np.where(a6a == 1, rng.lognormal(15.5, 0.7, n), rng.lognormal(17.2, 0.75, n))
        sector_energy_mult = np.select(
            [
                sector == "Food & Agro-Processing",
                sector == "Light Manufacturing",
                sector == "Retail & Wholesale",
                sector == "Services & Cold-Chain",
            ],
            [1.25, 1.35, 0.75, 1.15],
            default=1.0,
        )
        energy_ratio = np.clip(
            rng.beta(2.3, 14.0, n) * 0.45 * sector_energy_mult + 0.015 * (c11 / 50.0),
            0.005,
            0.35,
        )
        total_energy_cost = base_sales * energy_ratio
        fuel_share = np.clip(0.25 + 0.65 * (c11 / 100.0) + rng.normal(0, 0.08, n), 0.05, 0.95)
        n2f = total_energy_cost * fuel_share
        n2e = total_energy_cost * (1.0 - fuel_share)

        # Green practices proxy (0 to 3 count: energy audit/tracking, waste recycling, efficient equipment intent)
        green_practices = np.clip(
            rng.poisson(0.9 + 0.5 * k21 + 0.3 * (a6a == 2), size=n),
            0,
            3,
        )

        # Model A target: financially_excluded (1 = excluded, 0 = formally included)
        logit_excl = (
            np.log(cfg["excl_base"] / (1 - cfg["excl_base"]))
            - 0.65 * (a6a == 2)
            - 0.03 * np.minimum(firm_age, 25)
            - 0.85 * k21
            - 0.35 * exporter
            + 0.18 * female_owned
            + rng.normal(0, 0.65, n)
        )
        prob_excl = 1.0 / (1.0 + np.exp(-logit_excl))
        financially_excluded = rng.binomial(1, prob_excl)

        # Survey sampling weight
        wmedian = np.round(rng.gamma(2.0, cfg["w_scale"], n), 2)

        df_c = pd.DataFrame({
            "idstd": ids,
            "iso3": iso3,
            "country": cfg["name"],
            "a6a": a6a,
            "l1": l1,
            "b5": b5,
            "firm_age": firm_age,
            "sector": sector,
            "k21": k21,
            "female_owned": female_owned,
            "exporter": exporter,
            "c6": c6,
            "c9a": np.round(c9a, 2),
            "c11": np.round(c11, 2),
            "d2": np.round(base_sales, 2),
            "n2e": np.round(n2e, 2),
            "n2f": np.round(n2f, 2),
            "energy_intensity": np.round(energy_ratio, 4),
            "green_practices": green_practices,
            "financially_excluded": financially_excluded,
            "wmedian": wmedian,
            "data_source": "WBES_schema_benchmark_v1",
        })
        frames.append(df_c)

    full_df = pd.concat(frames, ignore_index=True)
    full_df.to_parquet("data/processed/msme_clean.parquet", index=False)

    summary = (
        full_df.groupby(["iso3", "country"], as_index=False)
        .agg(
            firms=("idstd", "count"),
            exclusion_rate=("financially_excluded", "mean"),
            avg_energy_intensity=("energy_intensity", "mean"),
            avg_outage_loss_pct=("c9a", "mean"),
            avg_green_practices=("green_practices", "mean"),
        )
    )
    summary.to_parquet("data/processed/country_summary.parquet", index=False)
    return full_df, summary


if __name__ == "__main__":
    df, country_df = generate_msme_dataset()
    print(f"Saved {len(df)} MSME rows to data/processed/msme_clean.parquet")
    print(country_df.to_string(index=False))