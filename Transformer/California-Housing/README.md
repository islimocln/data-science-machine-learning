# Do Transformations Improve the Model? California Housing Prices

Homework 5 (Transformation) for the Udemy course **Data Science & Machine Learning – 100 Day Bootcamp**.

Several columns of the dataset are strongly right-skewed. The project tests whether making them closer to a normal distribution
(square root, log, Box-Cox, Yeo-Johnson, quantile) gives better house price predictions.

## Dataset
[California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices) (Kaggle), taken from the course repository
[atilsamancioglu/MachineLearningNotebooks](https://github.com/atilsamancioglu/MachineLearningNotebooks) (`21-housing.csv`): 20,640 districts from the 1990 census.

## Results
**Skewness of the features** (training data)

| Column | Original | Log | Box-Cox |
|---|---|---|---|
| `total_rooms` | 4.34 | −1.09 | 0.12 |
| `total_bedrooms` | 3.54 | −1.04 | 0.11 |
| `population` | 5.56 | −1.07 | 0.12 |
| `households` | 3.47 | −1.10 | 0.12 |
| `median_income` | 0.90 | −0.37 | 0.00 |

**Test set** (30 %, same split as in the lesson). The best transformation of each model was chosen with 5-fold cross-validation on the training data.

| Model | R², no transformation | R², best transformation | Transformation |
|---|---|---|---|
| Linear regression | 0.626 | **0.648** | Box-Cox on features and target |
| KNN | 0.693 | 0.691 | Quantile on features |
| Random forest | 0.796 | 0.796 | Quantile on features |
| XGBoost | 0.818 | 0.818 | Quantile on features |

## Main findings
- Only linear regression really benefits. Tree-based models do not change, because these transformations keep the order of the values.
- Box-Cox normalises the columns much better than the plain log, which over-corrects them.
- The transformation should be chosen per column. In linear regression, the log helps the four size columns (cross-validation R² 0.607 → 0.630) but hurts `median_income` (→ 0.563), whose relationship with the price is already close to linear.
- Transforming the target lowers the MAE but raises the RMSE for KNN, random forest and XGBoost.
- The choice of model matters more than the transformation.

![Effect of feature transformations](reports/figures/03_feature_transform_effect.png)

## Project structure
```
.
├── data/
│   ├── raw/                 # original dataset
│   └── processed/           # high outliers of the target removed
├── notebooks/
│   └── transformation_california_housing.ipynb   # full analysis (executed, outputs included)
├── reports/
│   ├── skewness.csv
│   ├── log_by_column.csv
│   ├── cv_results.csv
│   ├── test_results.csv
│   └── figures/
└── requirements.txt
```

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/transformation_california_housing.ipynb
```
On macOS, XGBoost also needs the OpenMP library: `brew install libomp`.

## Limitations
- Districts with a house value above about $482,000 were removed, so the results do not apply to the most expensive areas.
- Neighbouring districts can be in both training and test data, so scores for new regions would probably be lower.
