---
title: "Executive Summary"
subtitle: "Predictive Modeling and Risk Scoring for Bank Customer Churn"
author: "Prakhar Porwal · December 2026"
---

## The issue

One in five customers of the European retail bank studied (2,037 of 10,000) closed their relationship. Today churn is usually recognised only after it happens, so retention efforts are reactive, untargeted and expensive. This project delivers an early-warning system that scores every customer's probability of leaving and explains the reasons.

## What was built

- **A churn prediction model** (XGBoost, chosen from five tested models) that gives each customer a churn probability from 0 to 100%.
- **Three risk bands** — Low, Medium and High — that turn probabilities into simple action tiers.
- **An interactive dashboard** (Streamlit) with a customer risk calculator, a what-if simulator for retention levers, a list of the highest-risk current customers and the key churn drivers.

## How well it works

Tested on 2,000 customers the model had never seen:

| | |
|---|---|
| Ranking quality (ROC-AUC) | **0.87** (1.0 = perfect, 0.5 = random) |
| Churners correctly identified | **61%** |
| Flagged customers who really churned | **64%** |
| Actual churn in the **High** risk band | **86%** |
| Actual churn in the **Low** risk band | **9%** |

Focusing on just the riskiest 10% of customers captures a group in which about 85% leave — four times the average rate.

## What drives churn

1. **Age** — risk climbs steeply after 40 and peaks at 51–60, where more than half of customers left.
2. **Number of products** — two products is the sweet spot (8% churn). Customers with three or four products almost all left (83–100%), which points to over-selling or poor product fit.
3. **Inactivity** — inactive members churn at nearly twice the rate of active ones (27% vs 14%).
4. **Germany** — churn is double that of France and Spain (32% vs 16–17%), despite German customers holding the largest balances.
5. **Gender** — women churn more often than men (25% vs 16.5%).

Credit score, salary and credit-card ownership have little influence. Churn is driven by **how customers engage with the bank**, not by their financial strength.

## Recommendations

1. **Target retention spending by risk score.** Start with the High band (about 1 in 10 customers) before broad campaigns.
2. **Re-activate dormant customers** with personalised outreach and digital onboarding. For a typical high-risk profile, the model estimates that re-activation plus a well-matched second product cuts churn risk from 82% to 40%.
3. **Cap product cross-selling at what customers need.** Promote a relevant second product, stop pushing a third or fourth, and review customers who already hold many products.
4. **Launch a life-stage offer for customers aged 40–60** (retirement, wealth and advisory services).
5. **Review the German market** for pricing and competitive pressure on affluent customers.
6. **Monitor and govern the model**: rescore monthly, track churn by risk band, retrain quarterly and use gender and geography only to guide investigation, never to treat customers differently.

## Caveats

The model learns from one year of historical data and shows associations, not proven cause and effect. Retention actions should be piloted with control groups before full rollout.
