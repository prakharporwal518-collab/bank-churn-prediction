---
title: "Predictive Modeling and Risk Scoring for Bank Customer Churn"
subtitle: "Research Paper — European Bank Customer Dataset"
author: "Prakhar Porwal · B.Tech CSE, LNCT Bhopal"
date: "December 2026"
---

## Abstract

Customer churn erodes customer lifetime value, revenue stability and cross-sell potential for retail banks. Using a dataset of 10,000 customers of a European bank (France, Germany and Spain), this study builds a predictive churn intelligence system that assigns each customer a churn probability before they leave, groups customers into risk bands and explains the drivers behind each prediction. Five classifiers were compared under stratified cross-validation. XGBoost achieved the best cross-validated ROC-AUC (0.863) and a test ROC-AUC of 0.867, with recall of 61% and precision of 64% at an F1-optimised threshold. On unseen customers the model's *High* risk band churned at 86%, against 9% for the *Low* band. SHAP analysis shows that age, number of products, activity status, German residence and gender are the dominant drivers. Customers holding three or more products and inactive middle-aged customers emerge as the most urgent retention targets.

## 1. Introduction

Traditional churn analysis explains *why* customers left after the fact. Modern retention needs the opposite: identifying customers who are *likely* to leave early enough to act through proactive retention campaigns, personalised offers and targeted engagement.

Banks often have rich customer-level data but lack (a) accurate churn prediction models, (b) quantitative churn risk scores and (c) explainable insights into churn drivers. As a result retention actions tend to be reactive, broad and costly.

**Objectives.** The primary objectives are to predict churn with high accuracy, generate churn probability scores and identify key churn drivers. Secondary objectives are to reduce false positives, keep the models interpretable and enable scenario-based ("what-if") risk analysis.

## 2. Data

The dataset contains 10,000 customer records from a single 2025 snapshot with 14 columns: identifiers (`CustomerId`, `Surname`, `Year`), demographics (`Age`, `Gender`, `Geography`), financial attributes (`CreditScore`, `Balance`, `EstimatedSalary`), relationship attributes (`Tenure`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`) and the target `Exited` (1 = churned, 0 = retained).

**Data quality.** There are no missing values and no duplicate customers. 2,037 customers (20.4%) churned, so the classes are imbalanced roughly 4:1, which makes plain accuracy a misleading metric.

![Target distribution](figures/01_target_distribution.png){width=45%}

## 3. Exploratory Data Analysis

![Churn rate by customer segment (dashed line = overall rate 20.4%)](figures/02_churn_by_segment.png)

**Geography.** German customers churn at 32.4%, roughly double France (16.2%) and Spain (16.7%). German customers also hold far higher balances (median ≈ €120k versus ≈ €62k elsewhere) and none of them have a zero balance, so geography is partly entangled with wealth.

**Activity.** Inactive members churn at 26.9% versus 14.3% for active members. The gap holds in every country and is widest in Germany (41.1% inactive vs 23.7% active).

**Number of products.** The relationship is strongly non-linear. Customers with two products have the lowest churn (7.6%), single-product customers churn at 27.7%, and customers with three or four products churn at 82.7% and 100% respectively. Only 326 customers hold three or more products, but 280 of them left. This points to over-selling or product dissatisfaction rather than deeper engagement.

**Age.** Age is the clearest individual signal. Churn rises from 7.5% for ages 18–30 to 34.0% for 41–50 and peaks at 56.2% for 51–60 before falling to 24.8% above 60. Churned customers average 44.8 years against 37.4 for retained customers.

**Gender, balance and credit card.** Women churn more than men (25.1% vs 16.5%) in all three countries. Customers with a zero balance churn less (13.8%) than those holding a balance. Credit card ownership has almost no relationship with churn (20.8% vs 20.2%).

![Distributions of numeric features by churn status](figures/03_numeric_distributions.png)

Credit score and estimated salary distributions are nearly identical for churned and retained customers, suggesting that churn here is behavioural and relationship-driven rather than driven by creditworthiness or income.

## 4. Methodology

### 4.1 Preprocessing
Identifiers (`CustomerId`, `Surname`, `Year`) were removed as non-informative. Missing values are handled by median (numeric) and mode (categorical) imputation; none were present. `Geography` and `Gender` were one-hot encoded and numeric features standardised.

### 4.2 Feature engineering
Six features were derived to capture relationship strength:

| Feature | Definition | Intent |
|---|---|---|
| Balance-to-salary ratio | Balance / (EstimatedSalary + 1) | Share of wealth held at the bank |
| Product density | NumOfProducts / (Tenure + 1) | Product depth per year of relationship |
| Engagement × products | IsActiveMember × NumOfProducts | Engaged multi-product use |
| Age × tenure | Age × Tenure | Life-stage loyalty interaction |
| Tenure / age | Tenure / Age | Share of adult life spent as a customer |
| Zero-balance flag | Balance = 0 | Dormant or transactional accounts |

Feature engineering is implemented inside the scikit-learn pipeline, so the deployed application and the what-if simulator rebuild these features exactly as in training.

### 4.3 Train–test strategy
Data were split 80/20 with stratification to preserve the 20.4% churn rate in both sets (8,000 training and 2,000 test customers). Within the training set, 5-fold stratified cross-validation produced out-of-fold probabilities used for model selection and for choosing each model's decision threshold. The test set was used only for final reporting.

### 4.4 Models
- **Logistic Regression** — interpretable baseline (class-balanced weights)
- **Decision Tree** — depth 6, minimum 20 samples per leaf
- **Random Forest** — 400 trees, depth 10, balanced subsampling
- **Gradient Boosting** — 300 trees, learning rate 0.05, depth 3
- **XGBoost** — 400 trees, learning rate 0.03, depth 4, row/column subsampling

Boosting models were trained unweighted so their outputs remain genuine probabilities; class imbalance was instead handled by selecting the threshold that maximises F1 on the cross-validation folds.

### 4.5 Evaluation metrics
Accuracy (overall correctness), precision (control of false churn alarms), recall (share of actual churners captured), F1 (balance of the two) and ROC-AUC (ranking quality independent of threshold).

## 5. Results

| Model | CV ROC-AUC | Threshold | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.768 | 0.57 | 0.753 | 0.427 | 0.617 | 0.505 | 0.777 |
| Decision Tree | 0.831 | 0.64 | 0.815 | 0.535 | 0.671 | 0.595 | 0.841 |
| Random Forest | 0.857 | 0.55 | 0.851 | 0.640 | 0.607 | 0.623 | 0.863 |
| Gradient Boosting | 0.861 | 0.35 | 0.859 | 0.670 | 0.604 | 0.636 | 0.869 |
| **XGBoost** | **0.863** | 0.35 | 0.851 | 0.638 | 0.612 | 0.625 | 0.867 |

Tree ensembles outperform the linear baseline by about 0.09 ROC-AUC, confirming strong non-linear effects (the U-shaped product curve and the age peak). XGBoost had the best cross-validated ROC-AUC and was selected; Gradient Boosting performs almost identically on the test set and is a valid alternative.

![ROC curves](figures/06_roc_curves.png){width=55%}

**Threshold matters.** At the default 0.5 threshold XGBoost reaches 86.8% accuracy but captures only 48.6% of churners. Lowering the threshold to 0.35 raises recall to 61.2% while precision stays at 63.8%. On the 2,000 test customers this corresponds to 249 churners correctly flagged, 158 missed and 141 false alarms.

![Confusion matrix — XGBoost](figures/08_confusion_matrix.png){width=40%}

**Risk banding.** Customers were grouped by predicted probability. On unseen test customers:

| Risk band | Probability | Customers | Actual churn rate |
|---|---|---|---|
| Low | < 30% | 1,547 | 9.0% |
| Medium | 30–60% | 266 | 40.2% |
| High | ≥ 60% | 187 | 86.1% |

The riskiest 10% of test customers churned at 84.5%, about four times the base rate. The scores therefore concentrate churners well enough to focus a limited retention budget.

![Predicted probability distribution by actual outcome](figures/12_probability_distribution.png){width=65%}

## 6. Explainability

Explainability is essential for regulatory compliance and business trust, so three complementary methods were applied to the selected model.

![SHAP summary — each dot is one test customer; red = high feature value](figures/10_shap_summary.png){width=70%}

**SHAP values** rank the drivers by mean absolute contribution: age (0.81), number of products (0.72), active membership (0.30), gender (0.24), German residence (0.22) and balance (0.14). Higher age pushes risk up; two products pushes risk down while three or four push it sharply up; being active lowers risk; being male lowers risk; living in Germany raises it.

![Partial dependence plots](figures/11_partial_dependence.png)

**Partial dependence** confirms these shapes on the probability scale: predicted churn rises from about 10% at age 30 to about 50% in the mid-50s; it drops to about 11% at two products and jumps to about 80% at three or more; balance has a nearly flat average effect once other features are known; and active membership lowers the average predicted probability by about 10 percentage points.

**Scenario analysis.** For a 48-year-old German woman with one product, a €110k balance and no recent activity, the model predicts 82% churn risk. Re-activating her lowers this to 67%; moving her to a second product lowers it to 58%; doing both lowers it to 40%. Adding a third product instead raises it to 97%. The Streamlit what-if simulator lets users explore such scenarios for any profile.

## 7. Recommendations

1. **Prioritise by score, not by segment.** Run retention campaigns on the *High* band (≈ 10% of customers, 86% churn) first, then the *Medium* band.
2. **Re-engagement for inactive members**, especially in Germany, where inactive churn reaches 41%: personalised contact, digital-banking onboarding and usage incentives.
3. **Target the two-product sweet spot.** Offer single-product customers one relevant second product, but **stop pushing third and fourth products**. Review customers who already hold 3–4 products for mis-selling or service problems.
4. **A life-stage programme for customers aged 40–60**, the highest-risk group, focusing on wealth, retirement and advisory needs.
5. **Investigate the German market**: high balances combined with high churn suggest competitors are winning affluent customers; review pricing and relationship management.
6. **Understand the gender gap** through surveys or complaints analysis rather than through differential treatment.
7. **Operationalise and monitor**: score customers monthly, track actual churn per risk band and retrain quarterly.

## 8. Limitations and Future Work

- The data is a single snapshot without transaction history, so the model cannot detect behaviour changes in the months before exit. Time-series features (falling balances, declining logins) would likely improve recall.
- Results are associations, not causal effects; recommended interventions should be validated with controlled A/B tests.
- Gender and geography are predictive, but using them directly in customer-facing decisions raises fairness and regulatory concerns. They should inform investigation rather than differential pricing.
- Future work: probability calibration, cost-sensitive thresholds based on actual retention-offer costs and customer value, survival analysis to predict *when* churn happens, and uplift modelling to target customers whose behaviour an intervention can change.

## 9. Conclusion

This project reframes churn from a backward-looking report into a forward-looking risk score. A tuned XGBoost model ranks customers well (ROC-AUC 0.867), its risk bands separate 9% from 86% churn on unseen data, and SHAP explanations make each score transparent. The strongest levers are behavioural and relationship-based (activity and product holding) rather than demographic, which gives the bank concrete, actionable options for retention strategy, product optimisation and loyalty building.
