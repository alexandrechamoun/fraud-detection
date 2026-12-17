# Credit Card Fraud Detection

Finding the 0.17% of card transactions that are fraud.

This notebook trains and compares two classifiers on 284,807 real transactions, only 492 of them fraudulent. The best model, a Random Forest, **catches 82% of fraud with 82% precision**.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

## Results

Measured on a held-out test set of 56,962 transactions, 98 of them fraud.

| Model | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.06 | 0.92 | 0.725 | 0.970 |
| **Random Forest** | **0.82** | **0.82** | **0.868** | 0.969 |
| Random Forest, threshold 0.3 | 0.71 | 0.89 | | |

In practice, the Random Forest caught 80 of the 98 frauds and raised 17 false alarms. Logistic Regression caught 90, but with 1,458 false alarms.

![Confusion matrices](outputs/confusion_matrices.png)

## Why not accuracy?

A model that labels every transaction as legitimate would score 99.83% accuracy and catch no fraud at all. ROC-AUC can mislead here too: both models score about 0.97, even though one raises about 86 times as many false alarms. Precision, recall and PR-AUC show the difference.

## How it works

1. **Split first:** 80/20 and stratified, so both sets keep the same fraud rate.
2. **Rebalance with SMOTE:** applied to the training set only, so no synthetic samples reach the test set.
3. **Train:** Logistic Regression as a baseline, then a Random Forest with 100 trees.
4. **Tune the threshold:** lowering it from 0.5 to 0.3 catches more fraud at the cost of more false alarms.

![Precision and recall by threshold](outputs/precision_recall_threshold.png)

<details>
<summary><b>More charts</b></summary>

![ROC curves](outputs/roc_curves.png)
![Feature importance](outputs/feature_importance.png)
![Feature correlation](outputs/feature_correlation.png)
![Class distribution](outputs/class_distribution.png)

</details>

## Limitations

- The scaler for `Time` and `Amount` is fitted before the split, so it sees the test set. It should be fitted on the training data only.
- The 0.3 threshold was checked on the test set. A separate validation set would give a fairer estimate.
- The results come from a single split with only 98 fraud cases. Cross-validation would show how much they vary.

## Run it

Requires Python 3.12 or newer.

```bash
git clone https://github.com/alexandrechamoun/fraud-detection.git
cd fraud-detection
pip install -r requirements.txt
mkdir data
```

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), put it in `data/`, then run:

```bash
jupyter notebook fraud_detection.ipynb
```

## Dataset

Transactions made by European cardholders in September 2013. Features `V1` to `V28` are PCA-transformed for confidentiality. `Time` and `Amount` are the original values.

## License

The code is released under the [MIT License](LICENSE). The dataset has its own terms on Kaggle.
