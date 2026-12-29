# Diabetes Prediction: Missing Values and Model Comparison

Homework for the Udemy course **Data Science & Machine Learning 2026 – 100 Day Bootcamp** (topic: AdaBoost and model comparison).

The project answers two questions:
1. Is it dangerous to fill missing values with the median, and is another method better?
2. How does AdaBoost compare with logistic regression, SVM and other classifiers?

## Dataset
[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) (Kaggle / NIDDK):
768 women aged 21 or older, eight measurements and `Outcome` (1 = diabetes, 34.9 %).
In five columns the value `0` means "not measured" (`Insulin` 48.7 %, `SkinThickness` 29.6 %).

## 1. Missing values
| Method | Insulin error (RMSE)* | AUC, logistic regression | AUC, random forest |
|---|---|---|---|
| Leave zeros | – | 0.832 | 0.823 |
| Median | 109.4 | 0.842 | 0.829 |
| KNN | 92.6 | 0.843 | 0.834 |
| **Regression** (`IterativeImputer`) | **87.5** | 0.843 | 0.831 |
| ⚠️ Median by `Outcome` (data leakage) | – | 0.869 | 0.941 |

\* 20 % of the known values were hidden and then estimated, 20 repeats. AUC: 5-fold cross-validation repeated 5 times.

- The plain median weakens real relationships (insulin–glucose correlation 0.61 → 0.45) but hardly changes the prediction score.
- Filling with the median of each outcome class looks excellent but uses the answer to create the features. It is **data leakage**.

![Insulin values created by each method](reports/figures/04_imputed_insulin.png)

## 2. Model comparison
All models use the same pipeline (regression imputation → scaling → model), tuned with `GridSearchCV`. Metrics are on the test set (154 patients).

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV ROC AUC |
|---|---|---|---|---|---|---|
| SVM | 0.688 | 0.568 | 0.463 | 0.510 | 0.817 | 0.847 |
| Logistic regression | 0.721 | 0.585 | 0.704 | 0.639 | 0.810 | 0.844 |
| KNN | 0.747 | 0.667 | 0.556 | 0.606 | 0.811 | 0.839 |
| **AdaBoost** | 0.727 | 0.630 | 0.537 | 0.580 | 0.812 | 0.838 |
| Gradient boosting | 0.740 | 0.667 | 0.519 | 0.583 | 0.809 | 0.837 |
| Random forest | 0.753 | 0.674 | 0.574 | 0.620 | 0.812 | 0.837 |
| Naive Bayes | 0.701 | 0.569 | 0.611 | 0.589 | 0.778 | 0.834 |
| Decision tree | 0.734 | 0.633 | 0.574 | 0.602 | 0.786 | 0.782 |
| Baseline (always no) | 0.649 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 |

- There is no clear winner: most models are within the variation between folds. AdaBoost is as good as the others, not better.
- A lower threshold for the SVM raises recall from 46 % to 83 % (9 missed patients instead of 29, 31 false alarms instead of 19).

## Project structure
```
.
├── data/
│   ├── raw/                 # original dataset
│   └── processed/           # zeros replaced with missing values
├── notebooks/
│   └── diabetes_model_comparison.ipynb   # full analysis (executed, outputs included)
├── reports/
│   ├── imputation_error.csv
│   ├── imputation_auc.csv
│   ├── best_parameters.csv
│   ├── model_results.csv
│   └── figures/
└── requirements.txt
```

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/diabetes_model_comparison.ipynb
```

## Limitations
- The test set is small (54 patients with diabetes), so small differences between models are not meaningful.
- The data covers only women of Pima heritage aged 21 or older. This is a learning project, not a medical tool.
