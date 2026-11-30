import streamlit as st, pandas as pd, numpy as np, joblib, json, shap
import plotly.express as px

st.set_page_config(page_title="Green Credit Readiness Scorer", layout="wide")

@st.cache_resource
def load():
    b = joblib.load("artifacts/model_access_real.joblib")
    refs = json.load(open("artifacts/refs.json"))
    met = json.load(open("artifacts/metrics_real.json"))
    summ = pd.read_parquet("data/processed/country_summary_real.parquet")
    return b, refs, met, summ, shap.TreeExplainer(b["model"])

b, refs, met, summ, expl = load()
FEATS, MED = b["features"], b["medians"]

st.title("Green Credit Readiness Scorer for MSMEs")
st.caption("Real World Bank Enterprise Surveys data: Nigeria 2025 and Kenya 2025 (2,061 firms). "
           "Decision support only, not a loan approval.")
tab1, tab2 = st.tabs(["Score an MSME", "Country dashboard"])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Business Criteria")
        country = st.selectbox("Country", ["Nigeria", "Kenya"])
        emp = st.number_input("Permanent full-time employees", 1, 5000, 15)
        age = st.number_input("Firm age (years)", 0, 100, 8)
        women = st.slider("Women share of workforce (%)", 0, 100, 30)
        export = st.slider("Export share of sales (%)", 0, 100, 0)
        st.caption("Click any of these that are applicable:")
        audited = st.checkbox("Financial statements externally audited")
        cert = st.checkbox("Internationally recognised quality certificate")
        web = st.checkbox("Has a website")
        multi = st.checkbox("Part of a multi-establishment firm")
    with c2:
        st.subheader("Access to Electricity")
        outages = st.number_input("Power outages in a typical month", 0, 100, 8)
        loss = st.slider("Sales lost to outages (%)", 0, 50, 5)
        gen = st.checkbox("Owns or shares a generator", value=True)
        gshare = st.slider("Electricity from generator (%)", 0, 100, 40) if gen else 0
        cost = st.slider("Electricity spend as % of annual sales", 0.0, 30.0, 5.0, 0.5)
        obst = st.selectbox("Electricity as an obstacle (0 none to 4 severe)", [0, 1, 2, 3, 4], index=3)
    with c3:
        st.subheader("Green practices")
        st.caption("Click on any of these practices that apply:")
        solar = st.checkbox("Uses on-site solar panels")
        emgmt = st.checkbox("Adopted energy management measures")
        co2 = st.checkbox("Monitors CO2 emissions")

    row = dict(MED)
    row.update(log_employees=np.log1p(emp), firm_age=age, export_share=export,
               audited=float(audited), quality_cert=float(cert), has_website=float(web),
               multi_establishment=float(multi), women_share=women / 100,
               outages_per_month=outages, outage_loss_pct=loss, generator=float(gen),
               gen_share=gshare, energy_cost_share=cost / 100, electricity_obstacle=obst,
               is_nigeria=int(country == "Nigeria"))
    X = pd.DataFrame([row])[FEATS]
    p = float(b["model"].predict_proba(X)[0, 1])

    pct = np.searchsorted(refs["cost_pctiles"], cost / 100) / 100
    green = 100 * (0.25 * solar + 0.25 * emgmt + 0.15 * co2
                   + 0.20 * (1 - gshare / 100) + 0.15 * (1 - min(pct, 1)))
    hi_ex, hi_gr = p >= 0.60, green >= b["green_cut"]

    seg = {(True, True): ("Q1: Excluded but green", "Pay-as-you-save solar financing or solar/equipment leasing"),
           (True, False): ("Q2: Excluded, low green", "Starter savings and small working-capital product plus an energy-efficiency advisory"),
           (False, True): ("Q3: Included and green", "Green asset finance for efficient equipment or solar on standard terms"),
           (False, False): ("Q4: Included, low green", "Working-capital line bundled with an energy audit")}[(hi_ex, hi_gr)]

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Exclusion probability", f"{p:.0%}")
    m2.metric("Green readiness (0-100)", f"{green:.0f}", help=f"Top-30% cut-off: {b['green_cut']:.0f}")
    m3.metric("Segment", seg[0])
    st.success(f"Suggested product: {seg[1]}")

    sv = expl.shap_values(X)[0]
    imp = pd.DataFrame({"feature": FEATS, "effect": sv}).reindex(
        pd.Series(sv).abs().sort_values(ascending=False).index).head(6)
    fig = px.bar(imp[::-1], x="effect", y="feature", orientation="h",
                 title="Top drivers (positive = pushes toward exclusion)")
    st.plotly_chart(fig, width="stretch")
    peer = summ[summ.country == country].iloc[0]
    st.caption(f"Peers in {country}: {peer.exclusion_rate:.0%} excluded, average green score "
               f"{peer.avg_green:.0f}, {peer.q1_share:.0%} in the Q1 segment.")

with tab2:
    st.subheader("Financial exclusion vs green readiness (WBES 2025)")
    st.dataframe(summ.round(3), width="stretch")
    st.plotly_chart(px.scatter(summ, x="avg_green", y="exclusion_rate", size="firms",
                    text="country", labels={"avg_green": "Average green score",
                    "exclusion_rate": "Share financially excluded"}), width="stretch")
    st.plotly_chart(px.bar(summ, x="country", y="q1_share",
                    title="Share of firms in Q1 (excluded but green)"), width="stretch")

with tab2:
    st.subheader("Top 10 drivers of financial exclusion")
    imp = pd.read_csv("artifacts/shap_importance.csv").head(10)
    names = {
        "is_nigeria": "Country (Nigeria vs Kenya)",
        "log_employees": "Firm size (employees)",
        "audited": "Externally audited accounts",
        "women_share": "Women's share of workforce",
        "energy_cost_share": "Electricity cost / sales",
        "firm_age": "Firm age",
        "outage_loss_pct": "Sales lost to outages",
        "gen_share": "Electricity from generator",
        "outages_per_month": "Outages per month",
        "electricity_obstacle": "Electricity as obstacle",
        "export_share": "Export share",
        "has_website": "Has a website",
        "quality_cert": "Quality certificate",
        "multi_establishment": "Multi-establishment firm",
        "generator": "Owns a generator",
    }
    imp["feature"] = imp["feature"].map(names).fillna(imp["feature"])
    fig_imp = px.bar(imp[::-1], x="mean_abs_shap", y="feature", orientation="h",
                     labels={"mean_abs_shap": "Average impact on exclusion probability (SHAP)",
                             "feature": ""})
    st.plotly_chart(fig_imp, width="stretch")
    st.caption("The same features drive access to formal finance in the opposite direction. "
               "Importance is measured across both countries; the model learned from real WBES data.")

with tab2:
    st.subheader("Model comparison: does a different model predict exclusion better?")
    cmp = pd.read_csv("artifacts/model_comparison.csv")
    fig_cmp = px.bar(cmp[::-1], x="cv_auc", y="model", orientation="h",
                     error_x="std", text="cv_auc",
                     labels={"cv_auc": "5-fold cross-validated ROC-AUC", "model": ""})
    fig_cmp.update_xaxes(range=[0.5, 0.8])
    fig_cmp.update_traces(texttemplate="%{text:.3f}", textposition="inside")
    st.plotly_chart(fig_cmp, width="stretch")
    st.caption("Axis starts at 0.5 (random guessing). Error bars show fold-to-fold spread. "
               "CatBoost was not run (download limits).")
    st.markdown(
        "**What we found**\n"
        "- The three tree-based models (ExtraTrees, LightGBM, XGBoost) score within 0.002 of each other, "
        "so none is clearly better for predicting exclusion probability.\n"
        "- A simple logistic regression is only about 0.02 behind, which suggests the limit is the data "
        "(about 1,000 firms per country), not the algorithm.\n"
        "- Averaging the four models gives the highest AUC (0.750 vs 0.742 for XGBoost) and the steadiest "
        "results across folds. The gain is under 0.01, so it is promising rather than proven; "
        "testing it on more countries is the next step.\n"
        "- The live scorer uses XGBoost because it supports exact SHAP explanations."
    )

with tab2:
    st.subheader("Key insights from exploratory analysis (WBES 2025)")
    eda = pd.read_csv("artifacts/eda_summary.csv")
    titles = list(eda["chart"].unique())
    for i in range(0, len(titles), 2):
        cols = st.columns(2)
        for col, t in zip(cols, titles[i:i + 2]):
            d = eda[eda.chart == t].sort_values("order")
            fig = px.bar(d, x="group", y="value", color="country", barmode="group", title=t,
                         labels={"value": "Share of firms", "group": "", "country": ""},
                         category_orders={"group": list(d["group"].unique())})
            fig.update_yaxes(tickformat=".0%")
            col.plotly_chart(fig, width="stretch")
    st.caption("Groups with fewer than 20 firms are hidden. These are associations in the survey, not causes.")
    st.markdown(
        "**Key insights**\n"
        "- **Size matters most.** Among Nigerian firms with under 10 employees, 86% have no formal credit; "
        "at 100+ employees it is 66%. Kenya: 60% falling to 37%.\n"
        "- **Audited accounts go with access.** Kenya: 64% excluded without an audit, 44% with one. "
        "Nigeria: 84% against 72%.\n"
        "- **Going green does not guarantee credit.** 71% of Nigerian firms that use solar still have no "
        "formal loan or credit line (Kenya: 33%).\n"
        "- **Nigerian firms are as green in practice as Kenyan ones, or more:** 22% use solar (Kenya 15%) and "
        "46% have energy management measures (Kenya 38%), yet they are far more excluded.\n"
        "- **Some patterns look counterintuitive.** Generator owners and firms reporting larger outage losses "
        "are less excluded in Kenya, probably because they are bigger or more formal. These are raw "
        "comparisons that do not control for firm size, so they are associations, not causes."
    )

with st.expander("Method and limitations"):
    st.write(f"Model A: XGBoost, holdout AUC {met['holdout_auc']}, 5-fold CV AUC {met['cv_auc']} "
             f"(+/- {met['cv_std']}), {met['n_firms']} firms. Excluded means no loan and no line of "
             "credit from a financial institution. Green score is a proxy index (solar, energy "
             "management, CO2 monitoring, generator share, energy cost share), not a validated "
             "measure. The outage and generator inputs feed both axes, so they are partly correlated. "
             "Country is the strongest driver of exclusion. Samples are about 1,000 firms per country.")