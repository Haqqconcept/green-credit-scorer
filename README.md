# Green Credit Readiness Scorer for MSMEs

**Live demo:** https://haqqconcept-green-credit-scorer-app-4cu9ht.streamlit.app/
**Team Lumen Credit:** Abdulhakeem Abdulhaqq Ayomide, Adefuye Covenant Obafinmihan, Shadrack Okute
**Track:** Finance

A decision-support app for lenders. It scores an MSME on two axes: the probability of
formal financial exclusion, and green readiness. It places the firm in a 2x2 segment and
suggests a financing product. The priority segment is Q1, "excluded but green".

## Data
World Bank Enterprise Surveys: Nigeria 2025 (1,037 firms) and Kenya 2025 (1,024 firms).
- Excluded = no loan and no line of credit from a financial institution (WBES `k82a`, `k82b`).
- Loan application, rejection and collateral variables are not used as features (label leakage).
- Raw microdata is not redistributed (WBES licence). Download both surveys from
  https://login.enterprisesurveys.org and place the .dta files in
  `data/raw/WBES_Nigeria2025_Data/` and `data/raw/WBES_Kenya2025_Data/`.
- The repo contains only model artifacts and group-level summaries, not firm-level records.

## Results
- **Model A (XGBoost, deployed):** holdout ROC-AUC 0.738; 5-fold CV 0.742 ± 0.008.
- **Exclusion rate:** Nigeria 79.8%, Kenya 48.9%.
- **Q1 "excluded but green":** 16.6% of firms (about 343 of 2,061); Nigeria 20.2%, Kenya 13.1%.
- **Strongest drivers (SHAP):** country, firm size, audit status, women's share of workforce, energy cost share.

### Model comparison (5-fold CV ROC-AUC, same folds for all models)
| Model | CV AUC |
|---|---|
| Ensemble (average of 4) | 0.750 |
| ExtraTrees | 0.743 |
| LightGBM | 0.742 |
| XGBoost (deployed) | 0.742 |
| Logistic regression (simple) | 0.724 |

The three tree-based models are within 0.002 of each other, so none is clearly better.
The ensemble is 0.008 ahead of XGBoost, which is under our 0.01 noise threshold: promising,
not proven. CatBoost was not run because of download limits. The live app keeps XGBoost
because it supports exact SHAP explanations.

### Key insights from exploratory analysis
- Smaller firms are far more excluded (Nigeria: 86% under 10 employees, 66% at 100+).
- Audited accounts go with access (Kenya: 64% excluded without an audit, 44% with one).
- 71% of Nigerian firms that use solar still have no formal credit (Kenya: 33%).
- These are raw comparisons that do not control for firm size; they are associations, not causes.

## Green readiness score (0-100)
A proxy index, not a validated measure: solar use (25), energy management measures (25),
CO2 monitoring (15), low generator share (20), low energy cost share (15).
Q1 means exclusion probability of 0.60 or more and a green score in the top 30%.

## App
- **Score an MSME:** enter a firm profile and get the exclusion probability, green score,
  segment, suggested product and the drivers behind the score.
- **Country dashboard:** country comparison, top-10 drivers, model comparison and EDA charts.

## Run it
```
pip install -r requirements.txt
python src/make_dataset_real.py
python src/train_real.py
python src/export_refs.py
streamlit run app.py
```
Optional, to reproduce the extra analysis (needs `pip install lightgbm catboost`):
```
python src/train_compare.py
python src/export_eda.py
```

## Repo structure
- `app.py`: Streamlit app (scorer and country dashboard)
- `src/`: data cleaning, training, model comparison, EDA export
- `artifacts/`: trained model, SHAP importance, metrics, model comparison, EDA summary
- `data/processed/`: country-level summary (firm-level data is not shared)
- `docs/`: WBES variable lists used
- `legacy_synthetic/`: an earlier prototype on simulated data, kept for reference

## Limitations
- The green score is a proxy; its weights were chosen by us.
- Outage and generator variables feed both axes, so the axes are partly correlated.
- Country is the strongest single driver; samples are about 1,000 firms per country.
- Exclusion probability is not a default-risk or creditworthiness measure.
- Product suggestions are decision support, not loan approvals; a lender still has to assess repayment capacity.