# Personal Credit Stress Simulator

### Behavioral Credit Risk Modeling & Early Warning System

## Project Overview

This project builds a **behavioral credit risk classification system** that simulates customer financial stress patterns and predicts risk segments (Low, Medium, High) using machine learning.

Rather than relying only on static financial ratios, this project emphasizes **trend-based behavioral signals** such as:

- Sustained credit utilization
- EMI burden persistence
- Delay streak patterns
- Liquidity deterioration
- Expense growth momentum

The goal is to demonstrate how early-warning behavioral signals can improve proactive credit risk monitoring and intervention strategies.

---

## Business Objective

To design a credit risk model that:

- Identifies early signs of financial stress
- Differentiates between temporary and persistent risk
- Captures liquidity resilience
- Supports proactive risk management decisions

This simulation mirrors real-world credit portfolio monitoring systems used in banking and fintech environments.

---

## 📂 Project Structure

```
personal-credit-stress-simulator/

├── notebooks/
│   ├── 02_data_generation.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_modeling.ipynb
│   └── 06_interpretability.ipynb
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── logit_model.pkl
│   └── xgb_model.pkl
│
├── reports/
│   └── insights.md
│
├── src/
│   ├── data_generation.py
│   ├── eda_utils.py
│   ├── feature_engineering.py
│   └── train.py
│
├── requirements.txt
└── README.md
```

---

## 🔎 Dataset Description

The dataset simulates multi-month financial behavior for individual customers, including:

- Monthly income (fixed + variable)
- Credit utilization
- EMI ratios
- Expense ratios
- Savings balance
- Payment delay frequency
- Income shocks
- Rolling behavioral metrics (3-month averages, growth rates)

Target variable:

- `risk_encoded`

  - 0 → Low Risk
  - 1 → Medium Risk
  - 2 → High Risk

Class distribution reflects realistic portfolio imbalance.

---

## Feature Engineering Highlights

Key engineered behavioral features:

- `utilization_3m_avg` → Sustained credit stress
- `delay_3m_count` → Repeated delinquency behavior
- `expense_growth_3m` → Spending acceleration signal
- `income_shock` → Sudden income decline detection
- `savings_to_income` → Liquidity buffer strength

The model emphasizes **trend-based features over single-period snapshots**, aligning with real-world risk monitoring logic.

---

## Models Implemented

### 1 Logistic Regression (Interpretable Baseline)

- Multiclass classification
- Class-balanced training
- Provides directional coefficient insights

### 2️ XGBoost (Production-Oriented Model)

- Gradient boosted trees
- Multiclass softprob objective
- Handles nonlinear feature interactions
- Optimized with class balancing

---

## Model Performance

### Logistic Regression

- Accuracy: **~92%**
- Strong recall for Medium and High segments
- Provides directional interpretability

### XGBoost

- Accuracy: **~96%**
- ROC-AUC (OVR): **~0.995**
- Strong precision and recall across all risk classes

Custom threshold tuning improved recall for High-risk customers while maintaining overall stability.

---

## 📈 Key Risk Drivers (Interpretability Findings)

### Top Behavioral Drivers (XGBoost)

1. **Credit Utilization**
2. **3-Month Average Utilization**
3. **Savings-to-Income Ratio**
4. **Delay Streak Count**
5. **EMI Burden**

### Insights

- Sustained utilization is more predictive than one-time spikes.
- Liquidity buffers strongly reduce risk probability.
- Repeated payment delays act as early warning signals.
- Behavioral trend signals outperform static financial metrics.

---

## Segment-Level Behavioral Differences

| Metric             | Low Risk | Medium Risk | High Risk  |
| ------------------ | -------- | ----------- | ---------- |
| Credit Utilization | Low      | Moderate    | High       |
| Delay Frequency    | Minimal  | Increasing  | Persistent |
| Savings Buffer     | Strong   | Moderate    | Weak       |
| EMI Burden         | Stable   | Elevated    | High       |

High-risk customers exhibit persistent credit stress combined with weakening liquidity.

---

## Business Implications

This model framework supports:

- Early intervention strategies
- Credit line monitoring policies
- Behavioral alert systems
- Risk-based segmentation
- Proactive delinquency prevention

Trend-based monitoring is more reliable than single-month analysis.

---

## How to Run

Install dependencies:

```
pip install -r requirements.txt
```

Run modeling notebook or execute training script:

```
python src/train.py
```

Models will be saved in the `/models` directory.

---

## 🏦 Real-World Relevance

This project demonstrates:

- Behavioral credit analytics
- Risk segmentation modeling
- Multiclass imbalance handling
- Interpretability for regulatory transparency
- Early-warning stress detection logic

The architecture reflects practical approaches used in credit risk analytics teams in banking and fintech organizations.

---

## 📌 Future Improvements

- Time-series validation (rolling window split)
- SHAP value analysis
- Model monitoring dashboard
- Drift detection
- Deployment API for real-time scoring

---

## 👤 Author

Tapabroto Nath
B.Tech CSE (AI Specialization)
Machine Learning & Risk Analytics Enthusiast
