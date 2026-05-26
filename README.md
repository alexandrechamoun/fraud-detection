# Credit Card Fraud Detection

A machine learning pipeline to detect fraudulent credit card transactions on a heavily imbalanced dataset (~0.17% fraud rate).

## Results

| Model | ROC-AUC | Fraud Recall | Fraud Precision |
|---|---|---|---|
| Logistic Regression | 0.974 | 0.90 | 0.07 |
| **Random Forest** | **0.999** | **0.85** | **0.90** |

### Class Distribution
![Class Distribution](outputs/class_distribution.png)

### ROC Curves
![ROC Curves](outputs/roc_curves.png)

### Confusion Matrices
![Confusion Matrices](outputs/confusion_matrices.png)

### Feature Importance
![Feature Importance](outputs/feature_importance.png)

### Precision vs Recall Threshold
![Precision Recall Threshold](outputs/precision_recall_threshold.png)

## Key Concepts Demonstrated

- **Class imbalance handling** – SMOTE (Synthetic Minority Over-sampling Technique) applied exclusively on the training set to avoid data leakage
- **Proper evaluation metrics** – ROC-AUC, Precision-Recall curves, and F1 over raw accuracy, which is misleading on imbalanced data
- **Threshold tuning** – Adjusting the decision boundary to trade off precision vs. recall based on business needs
- **Feature importance** – Identifying which PCA-transformed features drive fraud predictions

## Dataset

[Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

284,807 transactions made by European cardholders in September 2013. Features V1–V28 are PCA-transformed for confidentiality. `Time` and `Amount` are the original features.

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/fraud-detection.git
cd fraud-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset
# Place creditcard.csv in the data/ folder

# 4. Run the notebook
jupyter notebook fraud_detection.ipynb
```

## Project Structure

```
fraud-detection/
├── data/
│   └── creditcard.csv        # Download from Kaggle (not committed)
├── outputs/
│   ├── class_distribution.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── feature_importance.png
│   └── precision_recall_threshold.png
├── fraud_detection.ipynb     # Main notebook
├── requirements.txt
└── README.md
```

## Why Not Just Use Accuracy?

With 0.17% fraud rate, a model that predicts "legit" for every transaction achieves **99.83% accuracy** while catching **zero fraud**. This project uses ROC-AUC and Recall as primary metrics to actually measure model usefulness.

## Tech Stack

Python · scikit-learn · imbalanced-learn · pandas · matplotlib · seaborn
