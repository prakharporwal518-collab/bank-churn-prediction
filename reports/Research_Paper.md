---
title: "Predictive Modeling and Risk Scoring for Bank Customer Churn"
subtitle: "An Explainable Machine Learning Approach using XGBoost, SHAP and an Interactive Streamlit Dashboard"
author: "Prakhar Porwal · B.Tech Computer Science & Engineering, LNCT Bhopal"
date: "Unified Mentor Project · December 2026"
---

<div class="abstract">

**Abstract —** Customer churn directly reduces a retail bank's revenue, customer lifetime value and cross-selling potential. This paper presents an end-to-end churn intelligence system built on a dataset of 10,000 customers of a European bank operating in France, Germany and Spain, of whom 20.4% left the bank. After exploratory analysis, preprocessing and the engineering of six relationship-based features, five classifiers were trained and compared under stratified 5-fold cross-validation: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and XGBoost. XGBoost was selected for the highest cross-validated ROC-AUC (0.863 ± 0.010) and achieved a test ROC-AUC of 0.867 (95% bootstrap CI 0.845–0.887), with 61% recall and 64% precision at an F1-optimised threshold of 0.35. Its probabilities are well calibrated (Brier score 0.100 versus 0.162 for a no-skill baseline): the forecast of 2,025 churners (95% interval 1,963–2,088) closely matches the 2,037 who actually left. Customers placed in the model's High-risk band churned at 86%, against 9% in the Low band. SHAP explanations identify age, number of products, activity status, German residence and gender as the dominant drivers. Portfolio scenario analysis suggests that re-activating inactive members and moving single-product customers to a second product could together halve expected churn. The model is deployed as a public Streamlit dashboard with a risk calculator, what-if simulator and batch scoring.

**Keywords —** customer churn, risk scoring, XGBoost, SHAP, explainable AI, banking analytics, Streamlit

</div>

## 1. Introduction

Retaining an existing customer is generally far cheaper than acquiring a new one, and small improvements in retention can produce large gains in profitability [1]. In retail banking, a departing customer takes deposits, loan demand and future cross-sell opportunities with them. Churn management has therefore become a core analytics problem for banks.

Traditional churn reporting is backward-looking: it describes who left last quarter and why. Modern retention requires the opposite: identifying customers who are *likely* to leave early enough to act through proactive retention campaigns, personalised offers and targeted engagement. Machine learning makes this possible by learning patterns from historical customer behaviour and producing a probability of churn for every current customer [2].

However, a prediction alone is not enough. Banks operate under regulatory and governance expectations that automated decisions be explainable, and relationship managers will only act on scores they understand. This project therefore combines accurate gradient-boosted models with SHAP (SHapley Additive exPlanations) [5], which attribute each individual prediction to the features that drove it. The resulting system is delivered as an interactive web dashboard so that non-technical users can score customers, understand the reasons and test retention scenarios.

## 2. Problem Statement and Objectives

### 2.1 Problem statement
Banks often hold rich customer-level data but lack three capabilities: (i) accurate churn prediction models, (ii) quantitative churn risk scores for each customer, and (iii) explainable insights into what drives churn. As a result, retention actions are reactive, broad and costly — offers are sent to customers who would have stayed anyway, while customers who are genuinely at risk are missed.

### 2.2 Objectives
**Primary objectives**

- Predict customer churn (Exited = 1) with high discriminative accuracy.
- Generate a churn probability score (0–1) and a Low / Medium / High risk band for every customer.
- Identify and quantify the key drivers of churn.

**Secondary objectives**

- Reduce false positives so that retention budgets are not wasted.
- Keep the model interpretable at both global and individual-customer level.
- Enable scenario-based ("what-if") risk analysis and deploy the system as an interactive application.

## 3. Dataset Description

The dataset contains **10,000 customer records** from a single 2025 snapshot of a European retail bank, with 14 columns (Table 1). There are **no missing values and no duplicate customers**. 2,037 customers (**20.4%**) churned, giving a class imbalance of roughly 4:1.

**Table 1. Dataset attributes**

| Column | Type | Description |
|---|---|---|
| Year | Integer | Snapshot year (2025 for all rows) — removed |
| CustomerId, Surname | Identifier | Unique ID and surname — removed before modeling |
| CreditScore | Numeric | Creditworthiness (350–850) |
| Geography | Categorical | France (5,014), Germany (2,509), Spain (2,477) |
| Gender | Categorical | Male / Female |
| Age | Numeric | Customer age (18–92) |
| Tenure | Numeric | Years with the bank (0–10) |
| Balance | Numeric | Account balance (€); 36.2% of customers hold zero |
| NumOfProducts | Numeric | Products held: 1 (5,084), 2 (4,590), 3 (266), 4 (60) |
| HasCrCard | Binary | Credit card ownership |
| IsActiveMember | Binary | Activity indicator |
| EstimatedSalary | Numeric | Estimated annual salary (€) |
| **Exited** | **Binary target** | **1 = churned, 0 = retained** |

![Figure 1. Target distribution](figures/01_target_distribution.png){width=42%}

## 4. Methodology

The project follows a standard supervised-learning pipeline (Figure 2), implemented in Python with pandas, scikit-learn [3] and XGBoost [4].

<div class="flow">Raw data → Cleaning → Feature engineering → Encoding & scaling → Stratified split → 5-fold CV model training → Threshold tuning → Test evaluation → SHAP / PDP explanation → Streamlit deployment</div>

<p class="cap">Figure 2. Project pipeline</p>

### 4.1 Data preprocessing
Identifiers (`CustomerId`, `Surname`) and the constant `Year` column were removed because they carry no predictive information. The pipeline imputes missing numeric values with the median and categorical values with the mode (none were present, but this keeps the deployed model robust). `Geography` and `Gender` were one-hot encoded and numeric features standardised.

### 4.2 Feature engineering
Six features were derived to capture the strength of the customer relationship:

| Engineered feature | Definition | Intent |
|---|---|---|
| Balance-to-salary ratio | Balance / (EstimatedSalary + 1) | Share of wealth held at the bank |
| Product density | NumOfProducts / (Tenure + 1) | Product depth per year of relationship |
| Engagement × products | IsActiveMember × NumOfProducts | Engaged multi-product use |
| Age × tenure | Age × Tenure | Life-stage loyalty interaction |
| Tenure / age | Tenure / Age | Share of adult life spent as a customer |
| Zero-balance flag | Balance = 0 | Dormant or purely transactional accounts |

Feature engineering is implemented *inside* the scikit-learn pipeline, so the deployed application reconstructs these features exactly as in training — including when a user changes a single input in the what-if simulator.

### 4.3 Train–test strategy
The data were split **80/20 with stratification** (8,000 training, 2,000 test customers), preserving the 20.4% churn rate in both. Within the training set, **stratified 5-fold cross-validation** produced out-of-fold probabilities used for model selection and threshold tuning. The test set was touched only once, for final reporting, to avoid optimistic bias.

### 4.4 Models
- **Logistic Regression** — interpretable linear baseline with class-balanced weights.
- **Decision Tree** — depth 6, minimum 20 samples per leaf, balanced weights.
- **Random Forest** [6] — 400 trees, depth 10, balanced subsampling.
- **Gradient Boosting** [7] — 300 trees, learning rate 0.05, depth 3, 80% subsampling.
- **XGBoost** [4] — 400 trees, learning rate 0.03, depth 4, 80% row and column subsampling.

The boosting models were trained without class weights so that their outputs remain genuine probabilities; imbalance was instead handled by choosing the decision threshold that maximises F1 on the cross-validation folds.

### 4.5 Explainability and deployment
Model behaviour was explained with impurity-based feature importance, **SHAP TreeExplainer** values [5] (global and per customer) and **partial dependence plots**. The final pipeline, threshold and metadata were serialised with joblib and served through a **Streamlit** web application deployed on Streamlit Community Cloud.

## 5. Evaluation Metrics

Because only one customer in five churns, accuracy alone is misleading: a model that predicts "no churn" for everyone would be 79.6% accurate and useless. Five complementary metrics were therefore used, where TP, FP, TN and FN denote true/false positives and negatives:

| Metric | Formula | Business meaning |
|---|---|---|
| Accuracy | (TP + TN) / N | Overall share of correct predictions |
| Precision | TP / (TP + FP) | Of customers flagged, how many really churn — controls wasted retention spend |
| Recall | TP / (TP + FN) | Of real churners, how many are caught — controls lost customers |
| F1-score | 2·P·R / (P + R) | Balance between precision and recall |
| ROC-AUC | Area under ROC curve | Ranking quality across all thresholds [8]; 0.5 = random, 1.0 = perfect |

Probability quality was additionally assessed with the **Brier score** (mean squared error of predicted probabilities) and a **calibration curve** [9], and uncertainty with **bootstrap confidence intervals** [10].

## 6. Exploratory Findings and Results

![Figure 3. Churn rate by customer segment (dashed line = overall rate 20.4%)](figures/02_churn_by_segment.png)

**Age is the clearest single signal.** Churn rises from 7.5% for ages 18–30 and 12.1% for 31–40 to 34.0% for 41–50, peaking at **56.2% for 51–60** before easing to 24.8% above 60. Churned customers average 44.8 years versus 37.4 for retained customers.

**Number of products is strongly non-linear.** Customers with two products have the lowest churn (**7.6%**); single-product customers churn at 27.7%; customers with three or four products churn at **82.7% and 100%**. Although only 326 customers hold three or more products, 280 of them left — pointing to over-selling or product dissatisfaction rather than deeper engagement.

**Germany churns at double the rate** (32.4%) of France (16.2%) and Spain (16.7%). German customers also hold much larger balances (median ≈ €120k vs ≈ €62k) and none has a zero balance, so geography is entangled with wealth.

**Inactivity matters.** Inactive members churn at 26.9% versus 14.3% for active members, and the gap is widest in Germany. **Women** churn more than men (25.1% vs 16.5%) in every country. Credit-card ownership has almost no effect (20.8% vs 20.2%), and credit score and salary distributions are nearly identical for churned and retained customers.

![Figure 4. Distributions of numeric features by churn status](figures/03_numeric_distributions.png)

These findings indicate that churn in this bank is **behavioural and relationship-driven** rather than driven by creditworthiness or income.

## 7. Model Comparison

**Table 2. Model performance (CV on training data; test metrics at each model's tuned threshold)**

| Model | CV ROC-AUC | Threshold | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.768 | 0.57 | 0.753 | 0.427 | 0.617 | 0.505 | 0.777 |
| Decision Tree | 0.831 | 0.64 | 0.815 | 0.535 | 0.671 | 0.595 | 0.841 |
| Random Forest | 0.857 | 0.55 | 0.851 | 0.640 | 0.607 | 0.623 | 0.863 |
| Gradient Boosting | 0.861 | 0.35 | 0.859 | 0.670 | 0.604 | 0.636 | 0.869 |
| **XGBoost (selected)** | **0.863** | 0.35 | 0.851 | 0.638 | 0.612 | 0.625 | 0.867 |

Tree ensembles outperform the linear baseline by about **0.09 ROC-AUC**, confirming strong non-linear effects such as the U-shaped product curve and the age peak. XGBoost achieved the best cross-validated ROC-AUC and was selected; Gradient Boosting is statistically indistinguishable on the test set and is a valid alternative.

<div class="row">

![Figure 5. ROC curves (test set)](figures/06_roc_curves.png)

![Figure 6. XGBoost confusion matrix](figures/08_confusion_matrix.png)

</div>

**The threshold matters.** At the default threshold of 0.5, XGBoost reaches 86.8% accuracy but catches only 48.6% of churners. Lowering the threshold to 0.35 raises recall to **61.2%** while precision stays at 63.8%: on 2,000 test customers, 249 churners are correctly flagged, 158 are missed and 141 are false alarms.

![Figure 7. SHAP summary — each dot is one test customer; red = high feature value](figures/10_shap_summary.png){width=62%}

SHAP ranks the drivers by mean absolute contribution: **age (0.81), number of products (0.72), active membership (0.30), gender (0.24), German residence (0.22)** and balance (0.14). Partial dependence plots (Figure 8) confirm the shapes on the probability scale: predicted churn rises from about 10% at age 30 to about 50% in the mid-50s, drops to about 11% at two products and jumps to about 80% at three or more.

![Figure 8. Partial dependence plots — XGBoost](figures/11_partial_dependence.png)

## 8. Forecast, Uncertainty and Scenario Analysis

### 8.1 Churn forecast
Summing calibrated churn probabilities gives the expected number of churners. Using out-of-fold predictions, so that every customer is scored by a model that never saw them, the model forecasts **2,025 churners (95% interval 1,963–2,088)** against **2,037 actual**. The forecast also holds by segment:

| Geography | Customers | Forecast churners | Actual churners |
|---|---|---|---|
| France | 5,014 | 808 | 810 |
| Germany | 2,509 | 804 | 814 |
| Spain | 2,477 | 413 | 413 |

On the held-out test set the model forecast 408.8 churners (95% interval 381–437) versus 407 actual.

### 8.2 Uncertainty
- **Cross-validation stability:** fold ROC-AUCs ranged from 0.849 to 0.877 (mean **0.863 ± 0.010**), so performance does not depend on a lucky split.
- **Bootstrap 95% confidence intervals** (1,000 test-set resamples): ROC-AUC **0.845–0.887**, precision 0.591–0.688, recall 0.559–0.660, F1 0.582–0.664.
- **Calibration:** the Brier score is **0.100** versus 0.162 for a constant-rate baseline, and the calibration curve lies close to the diagonal (Figure 9) — e.g. customers scored around 0.80 churned at 0.85, and those scored around 0.27 churned at 0.30. The probabilities can therefore be read literally.

| Risk band | Probability | Test customers | Actual churn rate |
|---|---|---|---|
| Low | < 30% | 1,547 | 9.0% |
| Medium | 30–60% | 266 | 40.2% |
| High | ≥ 60% | 187 | 86.1% |

The riskiest 10% of test customers churned at **84.5%**, about four times the base rate.

<div class="row">

![Figure 9. Calibration curve](figures/13_calibration.png)

![Figure 10. Predicted probability by actual outcome](figures/12_probability_distribution.png)

</div>

### 8.3 Scenario analysis
The final model was applied to all 10,000 customers under hypothetical interventions, changing only the targeted attributes and recomputing the engineered features:

| Scenario | Expected churners | Reduction | High-risk customers |
|---|---|---|---|
| Baseline | 2,038 | — | 1,007 |
| Re-activate inactive German customers | 1,892 | 7.2% | 813 |
| Move 3–4-product customers to 2 products | 1,833 | 10.1% | 766 |
| Re-activate all inactive members | 1,590 | 22.0% | 507 |
| Move 1-product customers to 2 products | 1,339 | 34.3% | 550 |
| **Re-activate + second product (combined)** | **1,012** | **50.3%** | **287** |

![Figure 11. Portfolio scenario analysis](figures/14_scenarios.png){width=82%}

At the individual level, a 48-year-old German woman with one product and no recent activity is scored at **82%**; re-activation lowers this to 67%, a second product to 58%, and both together to **40%**. These estimates reflect associations learned from historical data, not proven causal effects, and should be validated with controlled experiments before budget decisions are made.

## 9. Streamlit Dashboard

The model is deployed as a public web application at **https://bank-churn-prakhar.streamlit.app** with six modules:

| Module | Function |
|---|---|
| Overview | Portfolio KPIs and churn rate by country, products, age band and activity |
| Risk Calculator | Enter a customer profile → probability gauge, risk band, churn flag and SHAP "why" chart |
| What-If Simulator | Change activity, products, balance and tenure → baseline vs scenario risk, sensitivity curves |
| Probability Distribution | Score histogram, risk-band counts, downloadable list of highest-risk active customers |
| Feature Importance | Global SHAP importance, ROC curves, partial dependence and model comparison table |
| Batch Scoring | Upload a CSV, receive probability, band and churn flag for every row |

![Figure 12. Risk Calculator — Germany, age 52: 78.5% probability with SHAP drivers](figures/15_app_risk_calculator.jpg){width=80%}

![Figure 13. What-If Simulator — re-activation plus a second product lowers risk from 82% to 40%](figures/16_app_whatif.jpg){width=80%}

Because the scikit-learn pipeline includes feature engineering, every page uses the same model artefact, so the calculator, simulator and batch scorer always agree.

## 10. Business Insights and Recommendations

1. **Prioritise by score, not by segment.** Focus retention campaigns on the High band (≈10% of customers, 86% churn) and then the Medium band; this concentrates spending on customers who would otherwise leave.
2. **Launch a re-engagement programme for inactive members**, especially in Germany, where inactive churn reaches 41%: personal outreach, digital-banking onboarding and usage-based incentives. Scenario analysis suggests up to a 22% reduction in expected churn.
3. **Target the two-product sweet spot.** Offer single-product customers one relevant second product, the strongest lever in scenario analysis (−34%), but **stop pushing third and fourth products**, and review customers who already hold 3–4 products for mis-selling or service problems.
4. **Create a life-stage proposition for customers aged 40–60**, the highest-risk group, covering retirement planning, wealth management and advisory services.
5. **Investigate the German market.** High balances combined with high churn suggest competitors are winning affluent customers; review pricing, rates and relationship management.
6. **Understand the gender gap** through surveys and complaint analysis rather than differential treatment.
7. **Operationalise and govern the model:** score customers monthly, track actual churn per risk band, retrain quarterly and use the dashboard's what-if module to plan campaigns.

## 11. Limitations and Future Work

**Limitations**

- The data are a single snapshot without transaction histories, complaints or digital-engagement logs, so the model cannot detect behaviour *changes* in the months before exit.
- Scenario results are associational; customers who choose a second product may differ from those who are persuaded to take one.
- Gender and geography are predictive, but using them directly in customer-facing decisions raises fairness and regulatory concerns. They should guide investigation, not differential pricing.
- The data come from one bank and one year; performance may differ in other markets or periods.

**Future work**

- Add time-series behavioural features (falling balances, declining logins) and survival analysis to predict *when* churn will occur.
- Use cost-sensitive thresholds based on the actual cost of retention offers and customer lifetime value.
- Apply uplift modelling and A/B tests to target customers whose behaviour an intervention can actually change.
- Monitor fairness metrics across gender and geography, and set up automated data-drift monitoring and retraining.

## 12. Conclusion

This project turns churn from a backward-looking report into a forward-looking, explainable risk score. A tuned XGBoost model ranks customers well (test ROC-AUC 0.867, 95% CI 0.845–0.887), produces calibrated probabilities that forecast total churn within 1% of the actual figure, and separates customers into risk bands with 9% to 86% churn. SHAP explanations make every score transparent, and the deployed Streamlit dashboard lets business users score customers, understand the reasons and test retention strategies. The strongest levers are behavioural — **activity and product holding** — rather than demographic, giving the bank concrete, actionable options for retention strategy, product optimisation and customer loyalty.

## References

<div class="refs">

1. Reichheld, F. F., & Sasser, W. E. (1990). Zero defections: Quality comes to services. *Harvard Business Review*, 68(5), 105–111.
2. Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research*, 218(1), 211–229.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 4765–4774.
6. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
7. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
8. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 861–874.
9. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 625–632.
10. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.
11. Unified Mentor. *Predictive Modeling and Risk Scoring for Bank Customer Churn* — project brief and European Bank customer dataset (10,000 records).
12. Porwal, P. (2026). *bank-churn-prediction* [Source code and Streamlit application]. GitHub: github.com/prakharporwal518-collab/bank-churn-prediction · Live app: bank-churn-prakhar.streamlit.app

</div>
