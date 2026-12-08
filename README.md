# Bias Audit of a Hiring Algorithm

Auditing a hiring/loan style classifier for demographic bias, reducing that bias with **IBM AI Fairness 360 (AIF360)**, and explaining individual decisions with **SHAP**. Built in Google Colab.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/hiring-bias-audit-aif360-shap/blob/main/bias_audit.ipynb)

---

## Objective
Examine a classifier for demographic disparities, measure fairness using standard metrics, apply bias mitigation techniques, and explain individual decisions to non-technical stakeholders.

## Dataset
**Adult Census Income** (UCI / Kaggle): about 32,500 rows and 15 columns.

| Item | Detail |
|---|---|
| Target | `income` (>50K is the favourable outcome, treated like "hired" or "approved") |
| Protected attribute | `sex` (Male = privileged, Female = unprivileged) |
| Optional | `race_white` can be used by changing the `PROTECTED` variable |

Download: search **"Adult Census Income"** on Kaggle and upload `adult.csv` in Colab when prompted.

## Workflow

1. **EDA**: missing values (stored as `?`), class imbalance, approval rate by sex and race, occupation, education and age patterns
2. **Preprocessing**: fill missing values, drop `fnlwgt` and `education`, encode target and protected attributes, one-hot encode categoricals, stratified 60/20/20 split, scale numeric features
3. **Baseline model**: Logistic Regression
4. **Measure bias** with AIF360:
   - Demographic parity: statistical parity difference, disparate impact
   - Equalized odds: equal opportunity difference, average odds difference
5. **Mitigation**:
   - Pre-processing: **Reweighing**
   - Post-processing: **Equalized Odds Postprocessing**, **Reject Option Classification**
6. **Compare models**: fairness metrics, group-wise selection rate / TPR / FPR, accuracy vs fairness trade-off
7. **SHAP explainability**: global importance, beeswarm plot, proxy feature analysis, waterfall plots for individuals, plain-English explanations

## Results

| Model | Accuracy | Stat. Parity Diff | Disparate Impact | Equal Opp. Diff | Avg Odds Diff |
|---|---|---|---|---|---|
| Baseline | | | | | |
| Reweighing | | | | | |
| EqOdds Post-proc | | | | | |
| Reject Option | | | | | |

*(fill in from your notebook output)*

## Key Findings
- The bias is already in the training data: men receive the favourable label far more often than women, and the model learns it.
- Reweighing reduces bias before training. Post-processing reduces it after training, without retraining.
- Fairness improvements usually cost some accuracy.
- Demographic parity and equalized odds cannot always both be satisfied.
- Removing the protected column is not enough. Features such as relationship and marital status act as proxies, and SHAP shows this.

## Tech Stack
Python, pandas, NumPy, scikit-learn, AIF360, SHAP, Matplotlib, Seaborn

## How to Run

**Colab (recommended)**
1. Click the Colab badge above.
2. Run the install cell, then upload `adult.csv` when asked.
3. Run the cells from top to bottom.

**Locally**
```bash
git clone https://github.com/YOUR_USERNAME/hiring-bias-audit-aif360-shap.git
cd hiring-bias-audit-aif360-shap
pip install -r requirements.txt
jupyter notebook
```

`requirements.txt`
```
numpy
pandas
matplotlib
seaborn
scikit-learn
aif360
shap
```

## Notes
- AIF360 prints warnings about optional modules (`fairlearn`, `inFairness`). They are harmless because this project doesn't use those algorithms.
- Fairness metrics are only one part of responsible AI. Real hiring or lending systems should keep a human in the loop.

## Author
**Ayush**: [GitHub](https://github.com/YOUR_USERNAME)
