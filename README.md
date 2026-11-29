# Green Credit Readiness Scorer for MSMEs

**Live demo:** https://haqqconcept-green-credit-scorer-app-4cu9ht.streamlit.app/
**Team Lumen Credit:** Abdulhakeem Abdulhaqq Ayomide, Adefuye Covenant Obafinmihan, Shadrack Okute

A decision-support app for lenders. It scores an MSME on two axes: probability of
formal financial exclusion, and green readiness. It then places the firm in a 2x2
segment and suggests a financing product. The priority segment is Q1, "excluded but green".

## Data
World Bank Enterprise Surveys: Nigeria 2025 (1,037 firms) and Kenya 2025 (1,024 firms).
- Excluded = no loan and no line of credit from a financial institution (WBES `k82a`, `k82b`).
- Application, rejection and collateral variables are not used as features (label leakage).
- Raw microdata is not redistributed (WBES licence). Download both surveys from
  https://login.enterprisesurveys.org and place the .dta files in
  `data/raw/WBES_Nigeria2025_Data/` and `data/raw/WBES_Kenya2025_Data/`.

## Results
- Model A (XGBoost): holdout ROC-AUC 0.738; 5-fold CV 0.742 ± 0.008.
- Exclusion rate: Nigeria 79.8%, Kenya 48.9%.
- Q1 "excluded but green": 16.6% of firms (about 343 of 2,061); Nigeria 20.2%, Kenya 13.1%.
- Strongest drivers (SHAP): country, firm size, audit status, energy cost share, outage losses.

## Green readiness score (0-100)
A proxy index, not a validated measure: solar use (25), energy management measures (25),
CO2 monitoring (15), low generator share (20), low energy cost share (15).
Q1 means exclusion probability of 0.60 or more and a green score in the top 30%.

## Run it
```
pip install -r requirements.txt
python src/make_dataset_real.py
python src/train_real.py
python src/export_refs.py
streamlit run app.py
```

## Repo structure
- `app.py`: Streamlit app (scorer and country dashboard)
- `src/`: data cleaning, training, and reference-file export
- `artifacts/`: trained model, SHAP importance, metrics
- `data/processed/`: country-level summary (firm-level data is not shared)
- `docs/`: WBES variable lists used
- `legacy_synthetic/`: an earlier prototype on simulated data, kept for reference

## Limitations
- The green score is a proxy; its weights were chosen by us.
- Outage and generator variables feed both axes, so the axes are partly correlated.
- Country is the strongest single driver; samples are about 1,000 firms per country.
- Exclusion probability is not a default-risk or creditworthiness measure.
- Product suggestions are decision support, not loan approvals.