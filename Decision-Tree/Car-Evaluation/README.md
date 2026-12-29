# Decision Trees on the Car Evaluation Dataset

Homework for the Udemy course **Data Science & Machine Learning 2026 – 100 Day Bootcamp** (topic: Decision Trees).

The project predicts how acceptable a car is, first as a class (`DecisionTreeClassifier`) and then as a score from 0 to 3
(`DecisionTreeRegressor`), and tunes the hyperparameters of both models with `GridSearchCV`.

## Dataset
[Car Evaluation](https://archive.ics.uci.edu/dataset/19/car+evaluation) (UCI, M. Bohanec, CC BY 4.0; also on
[Kaggle](https://www.kaggle.com/datasets/elikplim/car-evaluation-data-set)): 1,728 cars, six categorical features
(`buying`, `maint`, `doors`, `persons`, `lug_boot`, `safety`) and the decision `unacc` / `acc` / `good` / `vgood`.

## Results
80/20 stratified split, `random_state=42`. Metrics are computed on the test set.

**Classification**

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline (always `unacc`) | 0.699 | 0.206 |
| Tree, `max_depth=3` | 0.803 | 0.372 |
| Tree, default settings | 0.991 | 0.976 |
| Tree, tuned | 0.991 | 0.968 |

**Regression** (score 0–3)

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Baseline (always the mean) | 0.000 | 0.741 | 0.582 |
| Tree, `max_depth=3` | 0.574 | 0.484 | 0.276 |
| Tree, default settings | 0.968 | 0.132 | 0.012 |
| Tree, tuned | 0.976 | 0.115 | 0.014 |

Best parameters (5-fold cross-validation on the training data, 336 combinations per model):
- **Classifier:** `criterion="entropy"`, `max_depth=11`, `min_samples_split=2`, `min_samples_leaf=1`, `class_weight="balanced"`
- **Regressor:** `criterion="squared_error"`, `max_depth=11`, `min_samples_split=2`, `min_samples_leaf=2`

## Main findings
- Depth is the most important hyperparameter: `max_depth=3` underfits and never predicts `good` or `vgood`.
- Tuning gave a small improvement for the regressor and no real improvement for the classifier over the default tree.
- Cars with low safety or only two seats are always `unacc`. The number of doors matters least.

![Effect of max_depth](reports/figures/05_depth_curves.png)

## Project structure
```
.
├── data/
│   ├── raw/                 # original UCI files
│   └── processed/           # same data with a header row
├── notebooks/
│   └── decision_tree_car_evaluation.ipynb   # full analysis (executed, outputs included)
├── reports/
│   ├── classification_results.csv
│   ├── regression_results.csv
│   └── figures/
└── requirements.txt
```

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/decision_tree_car_evaluation.ipynb
```

## Limitations
- The data was generated from a rule-based model without noise, so the scores are higher than real data would give.
- The regression target is an ordered category; using it as a number assumes equal steps between classes.
- The test set has only 27 `good` and `vgood` cars, so macro F1 changes noticeably with one or two predictions.
