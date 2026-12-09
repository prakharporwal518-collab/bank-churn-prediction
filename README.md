# 🏦 Predictive Modeling & Risk Scoring for Bank Customer Churn
🔗 **Live demo:** https://bank-churn-prakhar.streamlit.app  
🎥 **Demo video:** [Watch on Google Drive](https://drive.google.com/file/d/12zJ84SIBz_hbLTQdPXnF6uN0N1BUkw0H/view)  
📘 **Research paper:** [reports/Research_Paper.pdf](reports/Research_Paper.pdf)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-model-green)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)

A machine-learning system that **predicts which bank customers are about to leave**, gives every customer a **churn probability (0–1)** and a **Low / Medium / High risk band**, and **explains why** using SHAP. It comes with an interactive Streamlit dashboard that includes a risk calculator and a what-if simulator.

> Project brief: *Unified Mentor — Predictive Modeling and Risk Scoring for Bank Customer Churn* (European Bank dataset).

---

## 📌 Problem

Banks hold rich customer data but usually find out about churn **after** it happens. Without churn probabilities and explainable drivers, retention campaigns are reactive, broad and costly. This project scores customers **before** they leave so the bank can target retention offers at the right people.

## 🗂️ Dataset

10,000 customers of a European retail bank (France, Germany, Spain), 14 columns, **no missing values**, 20.4% churn rate.

| Column | Description |
|---|---|
| CustomerId, Surname | Identifiers (dropped before modeling) |
| CreditScore | Creditworthiness |
| Geography | France / Spain / Germany |
| Gender | Male / Female |
| Age | Customer age |
| Tenure | Years with the bank |
| Balance | Account balance |
| NumOfProducts | Number of bank products |
| HasCrCard | Credit card ownership |
| IsActiveMember | Activity indicator |
| EstimatedSalary | Estimated annual salary |
| **Exited** | **Target: 1 = churned, 0 = retained** |

## 🔬 Methodology

1. **Preprocessing** – drop IDs, median/mode imputation, one-hot encoding (Geography, Gender), standard scaling
2. **Feature engineering** – balance-to-salary ratio, products per tenure year, active × products, age × tenure, tenure/age, zero-balance flag (built *inside* the sklearn pipeline so the app reproduces them exactly)
3. **Train/test strategy** – stratified 80/20 split + 5-fold stratified cross-validation
4. **Models** – Logistic Regression (baseline), Decision Tree, Random Forest, Gradient Boosting, XGBoost
5. **Threshold tuning** – F1-optimal decision threshold chosen on cross-validation folds (not the test set)
6. **Explainability** – feature importance, SHAP values, partial dependence plots
7. **Forecast & uncertainty** – out-of-fold churn forecast, bootstrap confidence intervals, calibration, portfolio what-if scenarios

## 📊 Results (held-out test set, 2,000 customers)

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.768 | 0.753 | 0.427 | 0.617 | 0.505 | 0.777 |
| Decision Tree | 0.831 | 0.815 | 0.535 | 0.671 | 0.595 | 0.841 |
| Random Forest | 0.857 | 0.851 | 0.640 | 0.607 | 0.623 | 0.863 |
| Gradient Boosting | 0.861 | 0.859 | 0.670 | 0.604 | 0.636 | 0.869 |
| **XGBoost (selected)** | **0.863** | 0.851 | 0.638 | 0.612 | 0.625 | 0.867 |

- XGBoost was selected for the highest **cross-validated** ROC-AUC; Gradient Boosting is effectively tied.
- **Risk bands work:** on unseen customers, the *High* band churned at **86%**, *Medium* at **40%**, *Low* at **9%**.
- The riskiest **10%** of customers churned at **~85%** — about **4×** the base rate.

### Forecast, uncertainty & scenarios

| | |
|---|---|
| Forecast churners (out-of-fold) | **2,025** (95% interval 1,963–2,088) vs **2,037** actual |
| ROC-AUC across CV folds | 0.863 ± 0.010 |
| Test ROC-AUC 95% bootstrap CI | 0.845 – 0.887 |
| Brier score (calibration) | 0.100 (no-skill baseline 0.162) |
| Re-activate inactive members | −22% expected churn |
| Move 1-product customers to 2 products | −34% expected churn |
| Both combined | −50% expected churn |

![Scenario analysis](reports/figures/14_scenarios.png)

![Model comparison](reports/figures/07_model_comparison.png)

## 💡 Key insights

| Driver | Finding |
|---|---|
| **Age** | Strongest driver; churn peaks at 51–60 (56%) vs 7.5% for 18–30 |
| **Number of products** | U-shape: 2 products = 7.6% churn; 3–4 products = 83–100% |
| **Activity** | Inactive members churn 27% vs 14% for active |
| **Geography** | Germany churns 32% — double France (16%) and Spain (17%) |
| **Gender** | Female 25% vs male 16.5% |
| Credit card | Almost no effect (20.8% vs 20.2%) |

![SHAP summary](reports/figures/10_shap_summary.png)

**What-if example** (German woman, 48, 1 product, inactive): baseline risk **82%** → re-activated **67%** → moved to 2 products **58%** → both **40%**.

## 🖥️ Streamlit app

| Module | What it does |
|---|---|
| Overview | KPIs and churn-by-segment charts |
| Risk Calculator | Enter a customer → probability gauge, risk band, churn flag, SHAP "why" chart |
| What-If Simulator | Change activity, products, balance, tenure → see risk move; sensitivity curves |
| Probability Distribution | Score distribution, risk-band counts, downloadable list of top at-risk customers |
| Feature Importance | Global SHAP importance, PDPs, ROC curves, model comparison table |
| Batch Scoring | Upload a CSV, download it scored |

![Risk calculator](reports/figures/app_2_risk.png)

## 🚀 Run it locally

```bash
git clone https://github.com/prakharporwal518-collab/bank-churn-prediction.git
cd bank-churn-prediction
python -m venv venv
# Windows: venv\Scripts\activate    Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

python src/eda.py        # EDA figures -> reports/figures/
python src/train.py      # trains all models -> models/churn_model.joblib + metrics.json
python src/uncertainty.py # forecast, confidence intervals, calibration, scenarios
streamlit run app.py     # opens the dashboard at http://localhost:8501
```

The trained model is already included, so `streamlit run app.py` works straight after installing.

## ☁️ Deploy (free) on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → pick the repo, branch `main`, file `app.py`.
3. Click **Deploy** and put the live link at the top of this README.

## 📁 Project structure

```
bank-churn-prediction/
├── app.py                      # Streamlit dashboard
├── data/European_Bank.csv      # dataset
├── src/
│   ├── features.py             # cleaning, feature engineering, pipeline
│   ├── eda.py                  # EDA figures + summary stats
│   ├── train.py                # training, evaluation, SHAP, PDP
│   └── uncertainty.py          # forecast, bootstrap CIs, calibration, scenarios
├── models/
│   ├── churn_model.joblib      # trained pipeline + threshold
│   ├── metrics.json            # all model metrics
│   ├── uncertainty.json        # forecast / CI / scenario results
│   └── eda_summary.json
├── notebooks/churn_analysis.ipynb
├── reports/
│   ├── Research_Paper.pdf / .md
│   ├── Executive_Summary.pdf / .md
│   └── figures/                # all charts + app screenshots
├── requirements.txt
└── README.md
```

## 📄 Deliverables

- 📘 [Research paper](reports/Research_Paper.pdf) – EDA, modeling, forecast & uncertainty, insights, recommendations
- 🎥 [Demo video](https://drive.google.com/file/d/12zJ84SIBz_hbLTQdPXnF6uN0N1BUkw0H/view) – walkthrough of the dashboard
- 📊 Streamlit dashboard – `app.py`
- 📝 [Executive summary](reports/Executive_Summary.pdf) – 2-page brief for non-technical stakeholders

## ⚠️ Limitations

- Single snapshot (2025) — no time dimension, so the model can't see behaviour *changes* before exit.
- Findings are associations, not causal effects; retention actions should be validated with A/B tests.
- Gender and geography are predictive but should be used carefully in decisions to avoid unfair treatment.

## 👤 Author

**Prakhar Porwal** — B.Tech CSE, LNCT Bhopal  
[LinkedIn](https://linkedin.com/in/prakhar-porwal-a7a117405) · [GitHub](https://github.com/prakharporwal518-collab)

## 📜 License

MIT — see [LICENSE](LICENSE).
