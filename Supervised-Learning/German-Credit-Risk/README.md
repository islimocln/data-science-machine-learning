# German Credit Risk: A Complete Supervised Learning Project

Supervised learning homework (Day 80–82) for the Udemy course **Data Science & Machine Learning – 100 Day Bootcamp**.

The project predicts which loan customers are a bad credit risk. It covers data cleaning, feature engineering, a comparison of ten classifiers,
hyperparameter tuning and a final score on an untouched test set.

## Dataset
[German Credit Risk – With Target](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk) (Kaggle, CC0), a simplified version of the
[UCI German Credit data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data): 1,000 customers, 9 features, 70 % good and 30 % bad risk.

## Final result
**LightGBM, test ROC AUC = 0.769** (95 % bootstrap interval 0.694–0.841, cross-validation 0.771).

A bad customer who is accepted costs 5, a good customer who is rejected costs 1 (cost table from the UCI documentation). On 200 test customers:

| Decision | Accuracy | Bad customers found | Total cost |
|---|---|---|---|
| Accept everyone | 0.70 | 0 of 60 | 300 |
| Reject everyone | 0.30 | 60 of 60 | 140 |
| LightGBM, default threshold | 0.75 | 30 of 60 | 170 |
| LightGBM, cost-based threshold | 0.60 | 48 of 60 | **128** |

## Model comparison (tuned)
| Model | CV ROC AUC | Test ROC AUC | Test accuracy | Test F1 |
|---|---|---|---|---|
| **LightGBM** | **0.771** | 0.769 | 0.750 | 0.545 |
| XGBoost | 0.770 | 0.776 | 0.785 | 0.613 |
| Gradient boosting | 0.767 | 0.770 | 0.755 | 0.533 |
| Random forest | 0.764 | 0.782 | 0.745 | 0.452 |
| SVM | 0.760 | 0.761 | 0.750 | 0.468 |
| AdaBoost | 0.759 | 0.772 | 0.745 | 0.541 |
| KNN | 0.755 | 0.777 | 0.720 | 0.300 |
| Logistic regression | 0.748 | 0.770 | 0.715 | 0.607 |
| Naive Bayes | 0.736 | 0.784 | 0.735 | 0.595 |
| Decision tree | 0.697 | 0.703 | 0.740 | 0.422 |

The final model was chosen by cross-validation (5 folds, repeated 5 times), not by the test set. Most differences are smaller than the variation between folds.

## Main findings
- **Missing values carry information.** A missing checking account means "no checking account", and these customers are the safest group (12 % bad risk).
  A separate category raised the AUC from 0.68 to 0.75, compared with filling in the most frequent value.
- New features (monthly payment, long loan, weak accounts, ...) gave only a small improvement.
- Accuracy is misleading here: the threshold with lower accuracy has the lower cost.
- `sex` adds no predictive value.

![Meaning of missing values](reports/figures/01_missing_meaning.png)

## Project structure
```
.
├── data/
│   ├── raw/                 # original Kaggle file
│   └── processed/           # cleaned dataset
├── notebooks/
│   └── german_credit_risk.ipynb   # full analysis (executed, outputs included)
├── reports/
│   ├── missing_value_test.csv
│   ├── feature_engineering_test.csv
│   ├── best_parameters.csv
│   ├── cv_results_tuned.csv
│   ├── test_results.csv
│   ├── final_decisions.csv
│   └── figures/
└── requirements.txt
```

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/german_credit_risk.ipynb
```
On macOS, XGBoost and LightGBM also need the OpenMP library: `brew install libomp`.

## Limitations
- The test set is small (200 customers, 60 bad risks), so the scores are uncertain.
- The data is from Germany in the 1970s and this version has only 9 of the 20 original features.
