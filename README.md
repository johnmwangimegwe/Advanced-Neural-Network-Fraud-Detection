# Building AI That Allocates Scarce Resources Without Leaving Anyone Behind

Fair fraud detection with Graph Neural Networks - presented at **AWS Community Day Kenya, Pwani Edition 2026**.

## What This Is

When resources are scarce - investigator attention, hospital beds, loans, trust - AI decides who gets help first. Without fairness constraints, it discriminates.

This project trains **nine models** on 10,000 insurance claims (5% fraud) under one identical evaluation framework, and shows that:

- **Graph structure alone cut demographic disparity up to 10×** - before any fairness engineering (NN DPD: 0.166 → plain GNNs: 0.009–0.026)
- **A fairness penalty in the loss function drove disparity to statistical parity** - Fair-Focal-GAT DPD = **0.0031**, a 98% reduction vs the neural network baseline
- **The predictive cost was ~2%** - GraphSAGE matched the best tabular model's PR-AUC (0.167 vs 0.171) at 20× less disparity
- **Fairness is multi-dimensional** - our hybrid passed demographic parity but failed equal opportunity; never report one fairness number

## Models Compared

| Family | Models |
|---|---|
| Tabular | Logistic Regression, Random Forest, XGBoost, Neural Network |
| Graph | GCN, GraphSAGE, GAT, Fair-Focal-GAT (fairness penalty + Focal Loss + GraphSMOTE) |
| Hybrid | XGBoost + GAT stacked ensemble |

All models share the same 38 SHAP/RFECV-selected features and the same stratified splits. Evaluated on PR-AUC, F1, Recall + DPD, EOD, DPR, merged into a composite ranking.

**Deployment recommendation: GraphSAGE** - highest F1 in the study, near-best predictive performance, 20× less disparity, and the only naturally inductive architecture (scores unseen claims without retraining).

## Quick Start

```bash
git clone https://github.com/johnmwangimegwe/Advanced-Neural-Network-Fraud-Detection.git
pip install torch torch-geometric scikit-learn xgboost imbalanced-learn shap pandas numpy matplotlib seaborn
jupyter notebook Advanced_Neural_Network_Fraud_Detection.ipynb
```

Run top to bottom. The notebook is self-contained: EDA → preprocessing → imbalance handling (SMOTENC for tabular, Focal Loss + GraphSMOTE for graphs) → k-NN similarity graph → 9 models → unified evaluation → fairness audit → master comparison → interpretation (SHAP + GAT attention) → conclusions.

Or open directly in Colab: **[CodeLab link](https://shorturl.at/xfPpR)**

## Key Idea

Total Loss = Classification Loss + λ × Fairness Penalty

The demographic parity penalty is computed on predicted probabilities - differentiable, so it sits *inside the gradient*. Every training step pushes toward accuracy AND equity. λ makes the trade-off a transparent, chosen policy decision instead of an invisible accident.

## Adapt It

Swap in your own dataset - bursary allocation, loan approvals, hospital triage. Anywhere demand exceeds supply and demographics are in the data, the framework transfers: build the similarity graph on your predictive features, pick your protected attribute, tune λ.

## Author

**John Mwangi Megwe** - Data Scientist & Researcher (GNNs + RL for equitable resource allocation).

- LinkedIn: [linkedin.com/in/john-megwe](https://www.linkedin.com/in/john-megwe-539982222/)
- GitHub: [github.com/johnmwangimegwe](https://github.com/johnmwangimegwe)
- Email: johnmwangimegwe@gmail.com

*If you're working on allocation, fairness, or GNNs in African contexts - let's talk.*