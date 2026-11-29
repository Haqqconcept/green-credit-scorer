import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.model_access import score_access_single
from src.model_green import score_green_single
from src.segmentation import assign_quadrant_and_product

st.set_page_config(
    page_title="Green Credit Readiness Scorer — MSMEs",
    page_icon="🌿",
    layout="wide",
)

FEATURE_LABELS = {
    "a6a": "Firm Size Class (1=Small, 2=Medium)",
    "l1": "Permanent Full-Time Workers",
    "firm_age": "Firm Age (Years)",
    "k21": "Externally Audited Financial Statements",
    "female_owned": "Female Ownership Flag",
    "exporter": "Export Activity",
    "c6": "Experienced Power Outages",
    "c9a": "Sales Loss from Outages (%)",
    "energy_intensity": "Energy Cost / Annual Sales",
    "c11": "Electricity from Generator (%)",
    "green_practices": "Green Practices Count (0-3)",
}

GREEN_THRESHOLD = 50.0


@st.cache_resource
def load_assets():
    df = pd.read_parquet("data/processed/msme_clean.parquet")
    country_df = pd.read_parquet("data/processed/country_summary.parquet")
    access_bundle = joblib.load("artifacts/model_access.joblib")
    green_bundle = joblib.load("artifacts/model_green.joblib")
    return df, country_df, access_bundle, green_bundle


df, country_df, access_bundle, green_bundle = load_assets()

st.title("🌿 Green Credit Readiness Scorer for MSMEs")
st.caption(
    "Dual-axis underwriting copilot estimating MSME credit exclusion risk, resource-efficiency readiness, "
    "and tailored green financing products."
)

tab1, tab2 = st.tabs(["🏦 Loan Officer MSME Scorer", "🌍 Country Inclusion vs. Green Readiness"])

with tab1:
    with st.sidebar:
        st.header("MSME Profile Inputs")
        countries = sorted(df["country"].unique())
        country_choice = st.selectbox(
            "Country",
            options=countries,
            index=countries.index("Nigeria") if "Nigeria" in countries else 0,
        )
        sector = st.selectbox("Sector", options=sorted(df["sector"].unique()))
        size_label = st.selectbox("Firm Size", options=["Small (5-19 staff)", "Medium (20-99 staff)"])
        a6a = 1 if size_label.startswith("Small") else 2
        l1 = st.slider("Full-Time Employees", min_value=5, max_value=99, value=14 if a6a == 1 else 42)
        firm_age = st.slider("Firm Age (Years)", min_value=1, max_value=45, value=6)
        k21 = st.selectbox("Externally Audited Accounts?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        female_owned = st.selectbox("Female-Owned?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        exporter = st.selectbox("Exports Goods/Services?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

        st.subheader("Energy & Outage Profile")
        c6 = st.selectbox("Power Outages Experienced?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        c9a = st.slider("Estimated Sales Lost to Outages (%)", min_value=0.0, max_value=35.0, value=12.0 if c6 == 1 else 0.0, step=0.5)
        c11 = st.slider("Share of Power from Generator (%)", min_value=0.0, max_value=85.0, value=55.0 if c6 == 1 else 5.0, step=1.0)
        d2 = st.number_input("Annual Sales (USD equiv.)", min_value=5000.0, max_value=50000000.0, value=120000.0, step=5000.0)
        energy_spend = st.number_input("Annual Electricity + Fuel Spend (USD equiv.)", min_value=100.0, max_value=10000000.0, value=14000.0, step=500.0)
        green_practices = st.slider("Green Practices (0=None, 3=Strong)", min_value=0, max_value=3, value=2)

    energy_intensity = float(np.clip(energy_spend / max(d2, 1.0), 0.001, 0.5))
    row_df = pd.DataFrame([{
        "country": country_choice,
        "sector": sector,
        "a6a": a6a,
        "l1": l1,
        "firm_age": firm_age,
        "k21": k21,
        "female_owned": female_owned,
        "exporter": exporter,
        "c6": c6,
        "c9a": c9a,
        "c11": c11,
        "d2": d2,
        "energy_intensity": energy_intensity,
        "green_practices": green_practices,
    }])

    prob_excluded, access_drivers = score_access_single(row_df, access_bundle)
    green_score, green_drivers = score_green_single(row_df, green_bundle)
    quadrant, product, rationale = assign_quadrant_and_product(
        prob_excluded, green_score, green_threshold=GREEN_THRESHOLD
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Exclusion Probability (Model A)", f"{prob_excluded * 100:.1f}%")
    m2.metric("Green Readiness Score (Model B)", f"{green_score:.1f} / 100")
    m3.metric("2x2 Segment", quadrant)

    st.info(f"**Recommended Product:** {product}\n\n**Underwriting Rationale:** {rationale}")

    col_left, col_right = st.columns([1.2, 1.0])

    with col_left:
        st.subheader("2x2 Quadrant Placement (Peer MSMEs)")
        sample_df = df[df["country"] == country_choice].copy()
        sample_df["excl_prob_est"] = access_bundle["model"].predict_proba(sample_df[access_bundle["features"]])[:, 1]
        fig_2x2 = px.scatter(
            sample_df,
            x="excl_prob_est",
            y="green_score",
            color="sector",
            opacity=0.55,
            labels={"excl_prob_est": "Predicted Exclusion Probability", "green_score": "Green Readiness Score (0-100)"},
            title=f"{country_choice} MSMEs: Exclusion Risk vs. Green Readiness",
        )
        fig_2x2.add_vline(x=0.5, line_dash="dash", line_color="gray")
        fig_2x2.add_hline(y=GREEN_THRESHOLD, line_dash="dash", line_color="gray")
        fig_2x2.add_trace(
            go.Scatter(
                x=[prob_excluded],
                y=[green_score],
                mode="markers+text",
                text=["Applicant"],
                textposition="top center",
                marker=dict(size=15, color="crimson", symbol="diamond"),
                name="Current Applicant",
            )
        )
        st.plotly_chart(fig_2x2, width="stretch")

    with col_right:
        st.subheader("Top SHAP Drivers")
        st.markdown("**Financial Exclusion Drivers (Model A)**")
        acc_df = pd.DataFrame(
            [(FEATURE_LABELS.get(k, k), round(float(v), 3)) for k, v in access_drivers],
            columns=["Driver", "SHAP Impact"],
        )
        st.dataframe(acc_df, hide_index=True, width="stretch")

        st.markdown("**Green Readiness Drivers (Model B)**")
        grn_df = pd.DataFrame(
            [(FEATURE_LABELS.get(k, k), round(float(v), 2)) for k, v in green_drivers],
            columns=["Driver", "SHAP Impact"],
        )
        st.dataframe(grn_df, hide_index=True, width="stretch")

with tab2:
    st.subheader("Cross-Country Overview: Exclusion Rate vs. Green Readiness")
    country_view = df.groupby(["iso3", "country"], as_index=False).agg(
        msme_sample=("idstd", "count"),
        exclusion_rate=("financially_excluded", "mean"),
        avg_green_score=("green_score", "mean"),
    )
    q1_map = (
        df.assign(is_q1=(df["financially_excluded"] == 1) & (df["green_score"] >= GREEN_THRESHOLD))
        .groupby("iso3")["is_q1"]
        .mean()
        .mul(100)
        .round(1)
    )
    country_view["exclusion_pct"] = (country_view["exclusion_rate"] * 100).round(1)
    country_view["avg_green_score"] = country_view["avg_green_score"].round(1)
    country_view["q1_priority_pct"] = country_view["iso3"].map(q1_map)

    fig_country = px.bar(
        country_view.sort_values("q1_priority_pct", ascending=False),
        x="country",
        y=["exclusion_pct", "avg_green_score", "q1_priority_pct"],
        barmode="group",
        labels={"value": "Rate / Score (% or 0-100)", "country": "Country", "variable": "Metric"},
        title="Country Comparison: Exclusion %, Avg Green Score, and Q1 Priority Share (%)",
    )
    st.plotly_chart(fig_country, width="stretch")

    st.dataframe(
        country_view[["country", "iso3", "msme_sample", "exclusion_pct", "avg_green_score", "q1_priority_pct"]],
        hide_index=True,
        width="stretch",
    )

with st.expander("ℹ️ Methodology & Data Architecture"):
    st.markdown(
        """
        - **Model A (Financial Exclusion Risk):** Gradient-boosted classifier (`XGBoost`) trained on pre-credit firm fundamentals (size, age, audited statements, outage exposure) with `SHAP` feature attribution.
        - **Model B (Green Readiness Index):** Composite `0–100` score combining sector-adjusted energy intensity, diesel-to-solar transition potential (outage losses and generator reliance), and green practices, paired with a tree surrogate and `SHAP` explainability.
        - **Data Schema:** Built directly on the World Bank Enterprise Surveys (WBES) variable schema and IMF Financial Access Survey (FAS) country benchmarks for seamless plug-and-play ingestion of partner lender or survey microdata.
        """
    )