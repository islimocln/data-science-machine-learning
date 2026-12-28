# Exploratory Data Analysis on the Iris Dataset

Homework for the Udemy course **Data Science & Machine Learning 2026 – 100 Day Bootcamp** (topic: Exploratory Data Analysis).

The project compares three iris species with charts and finds which measurements separate them best.

## Dataset
[Iris](https://archive.ics.uci.edu/dataset/53/iris) (UCI Machine Learning Repository, R. A. Fisher, 1936, CC BY 4.0):
150 flowers, 50 per species (*setosa*, *versicolor*, *virginica*), with sepal and petal length and width in cm.

Two rows of the UCI file (samples 35 and 38) differ from Fisher's article, as noted in `iris.names`. They are corrected in the notebook.

## Main findings
- Petal length and petal width separate the species best; sepal width is the weakest feature.
- *Setosa* does not overlap with the other species in petal size. *Versicolor* and *virginica* partly overlap.
- Petal length and petal width are strongly correlated (r = 0.96).
- Simpson's paradox: sepal length and width are negatively correlated overall (r = −0.12) but positively within each species.

![Sepal and petal scatter plots](reports/figures/04_scatter.png)

## Project structure
```
.
├── data/
│   ├── raw/                 # original UCI files
│   └── processed/           # corrected dataset with headers
├── notebooks/
│   └── iris_eda.ipynb       # full analysis (executed, outputs included)
├── reports/
│   ├── species_summary.csv
│   └── figures/
└── requirements.txt
```

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/iris_eda.ipynb
```
