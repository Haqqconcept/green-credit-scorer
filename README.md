# 🌿 Green Credit Readiness Scorer for MSMEs

**A Dual-Axis Machine Learning Underwriting Copilot for Financial Inclusion and Green Energy Transition**

A three-person team project developing a machine learning-powered decision-support application to identify Micro, Small, and Medium Enterprises (MSMEs) facing formal credit exclusion while possessing strong resource-efficiency and clean-energy transition potential across Nigeria and other African economies.

---

## 👥 Team & Contributions

**Team Name:** To be updated

| Team Member | Role | Key Responsibilities |
|---|---|---|
| Member 1 — To be updated | ML & Application Engineering (Engineering Lead) | System architecture, dataset and feature pipeline, machine learning models, SHAP explainability, and Streamlit application development. |
| Member 2 — To be updated | Financial Inclusion & Policy Research | MSME financial inclusion research, economic indicators, market analysis, and underwriting logic. |
| Member 3 — To be updated | Green Finance & Product Strategy | Green financing instruments, clean-energy transition strategy, product recommendations, and presentation development. |

---

## 🎯 1. Problem Statement

Across Sub-Saharan Africa, many Micro, Small, and Medium Enterprises experience significant operational challenges due to unreliable electricity supply, high energy expenditure, and limited access to affordable formal financing.

Many businesses depend heavily on diesel-powered generators, increasing operating costs and reducing profitability. At the same time, traditional credit assessment approaches may overlook businesses with limited formal financial records or conventional collateral despite their potential for productive investment.

This creates an opportunity to develop an alternative decision-support framework that considers both financial exclusion and green transition readiness.

## 💡 2. Proposed Solution

The **Green Credit Readiness Scorer** is a dual-axis machine learning underwriting copilot designed to evaluate MSMEs through two complementary dimensions:

### Model A — Financial Exclusion Risk

An XGBoost-based classification model that estimates the probability of an MSME experiencing formal financial credit exclusion.

The application considers business characteristics and operational indicators, including:

- Firm size.
- Number of permanent employees.
- Firm age.
- External financial audit status.
- Female ownership.
- Export activity.
- Electricity outage experience.
- Sales losses resulting from power outages.

SHAP-based feature attribution provides explanations of the factors influencing individual predictions.

### Model B — Green Readiness Score

A composite scoring framework that evaluates an MSME's resource-efficiency and clean-energy transition readiness on a scale of 0–100.

The framework incorporates:

- Energy expenditure relative to annual sales.
- Electricity outage exposure.
- Generator dependence.
- Sales losses associated with unreliable electricity.
- Existing green business practices.

A tree-based surrogate model and SHAP explainability are used to provide insights into the factors associated with green readiness scores.

### 2×2 MSME Segmentation

The application combines financial exclusion probability and green readiness to classify businesses into four segments.

The segmentation is designed to identify businesses that may benefit from targeted green financing interventions.

Particular attention is given to **Q1 — Excluded but Green**, representing businesses with high financial exclusion risk and strong green readiness.

Potential financing recommendations include:

- Pay-As-You-Save Solar Financing.
- Solar Equipment Leasing.
- Energy-Efficient Equipment Financing.

These recommendations are intended as decision-support suggestions rather than automatic loan approvals.

---

## 🏗️ 3. Project Architecture

The project follows a modular Python architecture.

```text
green-credit-scorer/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── make_dataset.py
│   ├── model_access.py
│   ├── model_green.py
│   ├── segmentation.py
│   └── train_pipeline.py
│
├── data/
│   └── processed/
│       ├── msme_clean.parquet
│       └── country_summary.parquet
│
├── artifacts/
│   ├── model_access.joblib
│   └── model_green.joblib
│
└── notebooks/
```

### Main Components

| Component | Description |
|---|---|
| app.py | Streamlit application and interactive dashboard. |
| make_dataset.py | Dataset generation module. |
| model_access.py | Financial exclusion prediction and explanation. |
| model_green.py | Green readiness scoring and explanation. |
| segmentation.py | MSME quadrant classification and product recommendation. |
| train_pipeline.py | Model training and artifact generation pipeline. |
| data/processed/ | Processed MSME and country-level datasets. |
| artifacts/ | Serialized machine learning model bundles. |

---

## 📊 4. Application Features

The Streamlit application contains two major interactive sections.

### A. Loan Officer MSME Scorer

Allows users to assess individual MSMEs using configurable business and energy-related inputs.

The application collects:

- Country and business sector.
- Firm size and workforce.
- Business age.
- Financial audit status.
- Female ownership and export activity.
- Power outage exposure.
- Estimated sales losses from outages.
- Generator electricity dependence.
- Annual business sales.
- Annual electricity and fuel expenditure.
- Existing green practices.

**Assessment outputs:**

1. Financial exclusion probability.
2. Green readiness score.
3. MSME quadrant classification.
4. Recommended green financing product.
5. Underwriting rationale.
6. SHAP-based model explanations.
7. Peer MSME comparison.

### B. Country Inclusion vs. Green Readiness Dashboard

Provides an aggregated cross-country perspective.

The dashboard presents:

- MSME sample sizes.
- Financial exclusion percentages.
- Average green readiness scores.
- Q1 priority segment percentages.

Interactive Plotly visualizations and comparison tables allow users to examine differences across countries.

---

## 🧠 5. Machine Learning & Explainability

The project integrates machine learning and explainable AI to support transparent decision-making.

**Financial Exclusion Model**

- Algorithm: XGBoost classifier.
- Task: Binary classification.
- Output: Estimated financial exclusion probability.
- Explainability: SHAP feature attribution.

**Green Readiness Model**

- Approach: Composite 0–100 readiness index.
- Explainability: Tree-based surrogate model with SHAP feature attribution.
- Output: Green readiness score and contributing feature explanations.

**Segmentation**

The two assessment dimensions are combined to assign MSMEs to actionable segments and generate relevant green financing recommendations.

---

## 🗂️ 6. Data Architecture

The application uses processed Parquet datasets:

- `msme_clean.parquet`: Firm-level MSME records.
- `country_summary.parquet`: Country-level benchmark data.

The application also loads two serialized model artifacts:

- `model_access.joblib`
- `model_green.joblib`

The project's methodology references the World Bank Enterprise Surveys (WBES) variable schema and IMF Financial Access Survey (FAS) country benchmarks.

Dataset provenance, licensing, and the distinction between actual survey observations, derived indicators, and synthetic benchmark records should be documented alongside the final dataset.

---

## ⚙️ 7. Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language. |
| Streamlit | Interactive web application. |
| Pandas | Data manipulation and analysis. |
| NumPy | Numerical computations. |
| Scikit-learn | Machine learning utilities. |
| XGBoost | Financial exclusion classification. |
| SHAP | Model explainability. |
| Plotly | Interactive visualizations. |
| PyArrow | Parquet data handling. |
| Joblib | Model serialization and loading. |

---

## 🚀 8. Installation & Local Execution

### Prerequisites

- Python 3.10 or a compatible version.
- Git.
- The project repository and required datasets and model artifacts.

### Step 1: Clone the repository

```bash
git clone https://github.com/<YOUR-USERNAME>/green-credit-scorer.git

cd green-credit-scorer
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the training pipeline (if required)

```bash
python -m src.train_pipeline
```

This step is intended for regenerating the model artifacts. It may not be necessary when the supplied artifacts are already available and compatible.

### Step 4: Launch the application

```bash
streamlit run app.py
```

The application should open in your default browser.

---

## ☁️ 9. Cloud Deployment

The application is designed for deployment using Streamlit Community Cloud.

Deployment procedure:

1. Push the project to a public GitHub repository.
2. Visit https://share.streamlit.io/.
3. Connect your GitHub account.
4. Select the `green-credit-scorer` repository.
5. Select the `main` branch.
6. Set the main file path to `app.py`.
7. Deploy the application.

The deployment environment must contain the required dependencies, processed datasets, and compatible model artifacts.

---

## ⚠️ 10. Limitations & Considerations

- Model predictions depend on the quality and representativeness of the underlying data.
- Financial exclusion probability should not be interpreted as a direct measure of creditworthiness or default risk.
- Green readiness scores are decision-support indicators and do not constitute a formal environmental certification.
- Financing recommendations require further assessment of business viability, repayment capacity, and lender requirements.
- Model performance and generalizability should be independently validated across countries and business sectors.
- Responsible deployment requires attention to data privacy, fairness, transparency, and potential algorithmic bias.

---

## 🔭 11. Future Development

Potential areas for further development include:

- Integration with real-world MSME survey and lender datasets.
- Broader country coverage across African economies.
- Model validation and performance benchmarking.
- Additional explainability and fairness assessments.
- Integration of more detailed renewable energy investment and payback calculations.
- API-based integration with financial institutions.
- Further development of green financing product recommendations.

---

## 🤝 12. Acknowledgement

This project is a collaborative effort combining machine learning engineering, financial inclusion research, and green finance strategy.

Our objective is to demonstrate how data science and explainable artificial intelligence can contribute to more inclusive financial decision-making while supporting sustainable energy transitions among African MSMEs.

---

**Project:** Green Credit Readiness Scorer for MSMEs  
**Repository:** `green-credit-scorer`  
**Deployment:** Streamlit Community Cloud  
**Project Type:** Machine Learning | Financial Inclusion | Green Finance | Explainable AI
