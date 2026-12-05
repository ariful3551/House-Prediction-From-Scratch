# House-Prediction-From-Scratch

A hands-on machine learning project that predicts California house prices. The goal is to learn the full workflow end to end: analyze the data with pandas, build the core algorithms from scratch with NumPy, then re-implement and compare them with scikit-learn.

## Learning approach

1. **Explore** the data with pandas, matplotlib and seaborn.
2. **Clean** the data and engineer features.
3. **Split and scale** using my own NumPy code (no leakage from the test set).
4. **Train models from scratch** with NumPy: linear regression (normal equation and gradient descent) and ridge regression.
5. **Re-implement with scikit-learn** and compare the results against my NumPy versions.
6. **Learn new tools step by step**: pipelines, cross-validation, tree-based models, tuning.

## Dataset

California Housing data: 20,640 rows, 9 numeric features and 1 categorical feature (`ocean_proximity`). The target is `median_house_value`.

## Key findings so far

**Data quality**
- Only `total_bedrooms` has missing values (207 rows, about 1%).
- `median_house_value` is capped at 500,001 (965 rows, 4.68%) and `housing_median_age` at 52 (1,273 rows, 6.17%). The model cannot learn real prices above the cap.
- About 6% of rows are IQR outliers in each of `total_rooms`, `total_bedrooms`, `population` and `households`, and a few per-household ratios are extreme (for example, `people_per_household` reaches 1,243).

**Distributions**
- `population`, `total_rooms`, `total_bedrooms` and `households` are strongly right-skewed (skewness 3.4 to 4.9). `log1p` removes most of the skew but overshoots slightly (to about -1). `median_income` becomes almost symmetric (1.65 to 0.23).

**Location**
- `INLAND` blocks have a median price of 108,500, about half of the coastal groups (214,850 to 233,800). `ISLAND` has only 5 rows, so its results are unreliable.
- The capped rows are concentrated near the coast (`NEAR BAY` 8.5%, `NEAR OCEAN` 8.0%, `INLAND` 0.4%), so errors for expensive coastal blocks are expected to be larger.
- Raw latitude and longitude are weakly correlated with price (-0.144 and -0.046), but the distance to the nearest of San Francisco and Los Angeles reaches -0.439.

**Correlation**
- `median_income` is by far the strongest raw feature (0.688); all other raw features are weak (-0.144 to 0.134). Without the capped rows, the income correlation is 0.643.
- `total_rooms`, `total_bedrooms`, `population` and `households` are strongly correlated with each other (0.86 to 0.98), so they carry largely the same information.
- Ratio features are more informative than raw counts: `bedrooms_per_room` has a correlation of -0.256, compared with 0.050 for `total_bedrooms`.

**Feature engineering and split**
- 17 features were built: log-transformed sizes and income, clipped ratio features, distance to the nearest major city, one-hot encoded `ocean_proximity` and a missing-value flag.
- The data is split 70/15/15 into train (14,447 rows), validation (3,096) and test (3,097) with a fixed seed. The three sets have similar mean price and capped share.
- Missing values and scaling are handled after the split, using statistics from the training set only. Validation and test means are close to, but not exactly, 0 (range -0.05 to 0.035), which is the expected result when no information leaks from them.

## Design decisions

- **No data leakage:** anything that learns from the data (median imputation, scaling) is fitted on the training set only and then applied to all three sets. Transformations that follow a fixed rule (log, ratios, one-hot encoding, distance) are done before the split.
- **Test set used once:** the validation set is for comparing models and tuning. The test set is touched only for the final evaluation.
- **Capped target:** models will be compared with and without the capped rows, and the limitation will be stated in the results.

## Limitations so far

- The target is capped at 500,001, so the model cannot learn the real prices of the most expensive houses.
- `ISLAND` has only 5 rows: 4 in train, 1 in validation and none in the test set, so the model cannot be evaluated on this group.
- A single random split is used for now. Cross-validation will measure how much results change between splits.
- City coordinates for the distance feature are approximate, and distance is measured in degrees, not kilometres.

## Project structure

```
House-Prediction-From-Scratch/
├── data/
│   └── raw/            # original housing.csv
├── notebooks/          # numbered analysis and modelling notebooks
├── src/
│   └── preprocessing.py   # NumPy split, median imputer, standard scaler
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Then open the notebooks in `notebooks/` in order. Notebook 06 creates `data/processed/housing_features.csv`, which the later notebooks read.

## Roadmap

- [x] Project setup
- [x] 01 Data overview (shape, dtypes, missing values, summary statistics)
- [x] 02 Distributions and skewness
- [x] 03 Capping and outliers
- [x] 04 Geographic analysis
- [x] 05 Correlation and key findings
- [x] 06 Cleaning and feature engineering
- [x] 07 Train/validation/test split and scaling in NumPy
- [ ] 08 Linear regression from scratch (normal equation, gradient descent)
- [ ] 09 Ridge regression and evaluation (MAE, RMSE, R²)
- [ ] 10 scikit-learn vs NumPy comparison
- [ ] 11 Cross-validation and tuning
- [ ] 12 Error analysis and limitations

## Results

Results will be added here once the models are trained.