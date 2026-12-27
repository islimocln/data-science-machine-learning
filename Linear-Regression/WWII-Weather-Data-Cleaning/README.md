# Linear Regression on WWII Weather Data

Homework for the Udemy course **Data Science & Machine Learning 2026 – 100 Day Bootcamp** (topic: Linear Regression).

The project cleans a real, messy weather dataset, explores it, and fits simple and multiple linear regression models
to predict the **daily maximum temperature (`MaxTemp`, °C)**.

## Dataset
[Weather Conditions in World War II](https://www.kaggle.com/datasets/smid80/weatherww2) (Kaggle, `smid80/weatherww2`):
daily summaries from 159 weather stations, 1940–1945, plus a station location table. Credit to the original dataset authors.

## Results

| Model | R² | RMSE (°C) | MAE (°C) |
|---|---|---|---|
| Simple: `MinTemp` | 0.770 | 4.03 | 3.14 |
| Multiple: `MinTemp`, `Precip`, `Latitude`, `Longitude`, `Elevation`, month (sin/cos) | 0.803 | 3.72 | 2.94 |

80/20 random train/test split, `random_state=42`. Metrics are computed on the test set.

## Data cleaning summary
119,040 raw rows × 31 columns → 115,021 rows × 16 columns. Full details are in [`reports/cleaning_log.csv`](reports/cleaning_log.csv).

- Dropped 19 columns that were >90 % empty or duplicated another column (date parts, inches copies).
- `Precip = 'T'` (trace) → `0.0` (16,753 rows); `Snowfall = '#VALUE!'` → `NaN` (44 rows).
- Removed 10 duplicate `(station, date)` rows.
- Found a **hidden placeholder**: `0 °F` (−17.78 °C) was stored where the real value was missing
  (474 `MaxTemp`, 468 `MinTemp`, 498 `MeanTemp`). It caused impossible `MaxTemp < MinTemp` rows and huge residuals. Set to `NaN`.
- Merged station name, country, latitude, longitude and elevation (elevation `9999` = unknown → `NaN`).
- Dropped rows missing the target or a model feature.
- Outliers were flagged (IQR) but kept, because the extreme values are real (Arctic stations, desert temperature swings).
- `MeanTemp` is excluded from the models because it is computed from the target (data leakage).

## Project structure
```
.
├── data/
│   ├── raw/                 # original Kaggle CSVs
│   └── processed/           # cleaned dataset
├── notebooks/
│   └── linear_regression_weather_ww2.ipynb   # full analysis (executed, outputs included)
├── reports/
│   ├── cleaning_log.csv
│   ├── model_results.csv
│   └── figures/
└── requirements.txt
```

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/linear_regression_weather_ww2.ipynb
```

## Limitations
- Consecutive days at one station are correlated, so the random split is somewhat optimistic.
- Residuals are right-skewed with a few large errors (desert days with very large day/night swings).
- One global line is a simplification; different climates may need separate models.
