# Adult Census Income Prediction and Fairness Analysis

## Overview

This project focuses on predicting whether an individual earns more than $50K annually using the Adult Census Income dataset.

Along with building a Machine Learning classification model, the project explores algorithmic bias and fairness in Machine Learning.

It investigates whether protected attributes such as sex influence model predictions and applies different bias mitigation techniques to improve fairness.

## Objectives

- Explore and understand the Adult Census Income dataset.
- Perform data cleaning and preprocessing.
- Build a Logistic Regression classification model.
- Evaluate model performance.
- Identify potential bias in the dataset and predictions.
- Apply fairness mitigation techniques.
- Compare model accuracy and fairness.
- Explain model predictions using SHAP.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- AIF360
- SHAP
- Jupyter Notebook

## Dataset

**Adult Census Income Dataset**

The dataset contains demographic and employment-related information about individuals.

### Important Features

- Age
- Workclass
- Education
- Education Number
- Marital Status
- Occupation
- Relationship
- Race
- Sex
- Capital Gain
- Capital Loss
- Hours Per Week
- Native Country

**Target Variable:** Income

The target is divided into two categories:

- `<=50K`
- `>50K`

## Project Workflow

### 1. Data Exploration

- Loaded the Adult Census Income dataset.
- Checked dataset dimensions and data types.
- Identified missing values represented by `?`.
- Checked duplicate records.
- Analyzed income distribution.
- Explored income distribution across sex and race.
- Visualized relationships between age, education, occupation and income.
- Created correlation heatmaps.

### 2. Data Preprocessing

- Replaced missing values with appropriate representations.
- Handled missing categorical values using `Unknown`.
- Removed unnecessary columns.
- Encoded categorical variables.
- Converted the target variable into binary labels.
- Encoded protected attributes.
- Split data into training, validation and testing sets.
- Applied StandardScaler to continuous numerical features.

Stratified splitting was used to maintain the distribution of income labels and protected groups.

### 3. Baseline Logistic Regression

Built a Logistic Regression classifier using Scikit-learn.

Evaluated the baseline model using:

- Accuracy
- Balanced Accuracy
- ROC-AUC
- Confusion Matrix

### 4. Fairness Analysis Using AIF360

Used the AI Fairness 360 (AIF360) toolkit to evaluate bias in the dataset and model predictions.

Protected attribute: Sex

Fairness metrics include:

- Statistical Parity Difference
- Disparate Impact
- Equal Opportunity Difference
- Average Odds Difference

### 5. Bias Mitigation Techniques

Explored different approaches to reduce algorithmic bias.

**Reweighing**

A preprocessing technique that assigns different weights to training samples to reduce the relationship between protected attributes and target labels.

**Equalized Odds Post-processing**

Adjusts model predictions to reduce differences in true positive and false positive rates across groups.

**Reject Option Classification**

Adjusts predictions for individuals near the decision boundary to improve fairness between privileged and unprivileged groups.

### 6. Model Comparison

Compared the following approaches:

- Baseline Logistic Regression
- Logistic Regression with Reweighing
- Equalized Odds Post-processing
- Reject Option Classification

Analyzed the trade-off between predictive performance and fairness.

### 7. Model Explainability Using SHAP

Used SHAP (SHapley Additive exPlanations) to understand how different features influence model predictions.

Explored:

- Global Feature Importance
- SHAP Summary Plot
- Individual Prediction Explanations
- Waterfall Plots
- Protected Attribute Influence
- Potential Proxy Bias

Also examined whether other features could indirectly represent protected attributes.

## Visualizations

- Income distribution plots
- Income comparison by sex and race
- Age distribution by income
- Education vs income plots
- Correlation heatmap
- Confusion matrix
- ROC curve
- Fairness metric comparison
- Group-wise outcome comparison
- Accuracy vs fairness trade-off
- SHAP feature importance
- SHAP summary plots
- Individual prediction waterfall plots

## Key Learnings

- Understanding classification using Logistic Regression.
- Identifying bias in real-world datasets.
- Understanding protected and unprotected attributes.
- Learning fairness evaluation metrics.
- Applying preprocessing and post-processing bias mitigation techniques.
- Understanding the trade-off between accuracy and fairness.
- Using SHAP to explain Machine Learning predictions.
- Identifying proxy bias in Machine Learning models.

## Installation and Setup

Clone the repository:

```bash
git clone <repository-url>
```

Navigate to the project directory:

```bash
cd <repository-folder>
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn shap aif360 jupyter
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

**Dataset Requirement:** Place the `adult.csv` dataset in the appropriate working directory before executing the notebook.

Open the notebook and execute the cells sequentially.

## Conclusion

This case study demonstrates that building an accurate Machine Learning model is not the only important part of model development.

It is equally important to understand whether predictions are fair across different groups.

By combining Logistic Regression, AIF360 and SHAP, this project explores bias detection, fairness mitigation and model explainability.

---

**Author:** Ayush Pal

**Tools:** Python | Pandas | NumPy | Scikit-learn | AIF360 | SHAP | Matplotlib | Seaborn
