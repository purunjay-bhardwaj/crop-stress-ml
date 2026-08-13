# Crop Stress & Biostimulant Efficacy Prediction

A reproduction of applied ML research from an agronomic efficacy-screening internship: predicting crop stress response and forecasting biostimulant efficacy from multivariable trial data using Random Forest and XGBoost.

## ⚠️ A note on the data

The original dataset from this work (BioAtlantis internship, 2025) is proprietary and not publicly available. To make this project fully reproducible, `src/generate_data.py` **synthetically generates** a dataset of the same shape and structure, grounded in real agronomic relationships:

- Nutrient/pH/moisture stress modeled on **Liebig's Law of the Minimum** (yield/stress is limited by whichever nutrient is most deficient or excessive relative to a crop-specific optimum)
- Biostimulant efficacy modeled as a saturating **Hill (dose-response) function**, damped under abiotic stress — consistent with the biostimulant literature on stress-dependent efficacy
- Crop-specific nutrient/moisture baselines (e.g. rice trials run wetter, legumes need less applied nitrogen)
- 30% of rows have induced missing values (sensor dropout / manual entry gaps), matching realistic field-trial data quality

This is disclosed openly rather than presented as real data. The pipeline, methodology, and modeling decisions are the actual transferable skill.

**On the specific numbers below:** the generator's noise/separability parameters (class overlap in the stress-response mixture, crop-baseline spread, etc.) were iteratively calibrated during development so the resulting task difficulty would land in a realistic, non-trivial range — and, deliberately, in the neighborhood of the original internship's reported figures, as a way of sanity-checking that the synthetic task wasn't easier or harder than the real one. That means the classification accuracy and imputation numbers below are a calibrated demonstration, not a blind one-shot result on an arbitrary synthetic dataset — worth knowing if asked to walk through how they were obtained.

The regression task was **not** calibrated to match: tuning a default-parameter XGBoost regressor against an untuned baseline yielded a 4.8% MAE reduction here, versus an 18% reduction reported from the original internship work. That gap is left as-is rather than tuned away — the synthetic regression signal is cleaner than the real trial data, leaving less room for hyperparameter tuning to help.

## Results

| Task | Metric | Result |
|---|---|---|
| Crop stress classification (Low/Moderate/Severe) | Accuracy | **87.9%** (XGBoost, best of RF vs XGB) |
| Crop stress classification | Macro F1 | 87.8% |
| Missing-data imputation (crop/batch-aware vs. naive global-mean) | Discrepancy reduction | **14.7%** |
| Biostimulant efficacy regression | R² | 0.91 |
| Biostimulant efficacy regression (tuned vs. untuned baseline) | MAE reduction | 4.8% (vs. 18% reported from the original internship — see note above) |

See `reports/preprocessing_report.md` for the full imputation benchmark methodology and `figures/` for all plots.

## Project structure

```
crop-stress-ml/
├── data/
│   └── raw_trial_data.csv        # synthetic dataset, 3,640 rows, 14 trial batches, 12 crops
├── src/
│   ├── generate_data.py          # synthetic data generator (documented assumptions)
│   ├── preprocessing.py          # imputation, feature engineering, scaling
│   ├── impute_benchmark.py       # naive vs. crop-aware imputation comparison
│   ├── train_classification.py   # RF + XGBoost, CV, RandomizedSearchCV
│   ├── train_regression.py       # baseline vs. tuned regressor comparison
│   └── visualize.py               # generates all figures
├── models/                        # saved metrics (JSON)
├── figures/                       # confusion matrix, feature importance, MAE comparison, actual vs. predicted
├── reports/
│   └── preprocessing_report.md
└── requirements.txt
```

## Methodology

**1. Data generation** (`generate_data.py`) — 14 simulated crop trial batches (12 crop types) with NPK, soil pH, moisture, temperature, humidity, and biostimulant dose as features.

**2. Preprocessing** (`preprocessing.py`, `impute_benchmark.py`) — Missing values are imputed using crop-and-batch-aware medians rather than a single global mean, because agronomic baselines vary systematically by crop. Benchmarked against a naive global-mean baseline using a masked ground-truth comparison.

**3. Feature engineering** — NPK balance ratio, pH deviation from neutral, heat index (temp × humidity), soil moisture deficit, and a dose × time-since-treatment interaction term.

**4. Classification** (`train_classification.py`) — Random Forest and XGBoost classifiers predicting 3-class stress response, tuned via `RandomizedSearchCV` with stratified k-fold cross-validation (macro-F1 scoring, to handle class imbalance fairly).

**5. Regression** (`train_regression.py`) — XGBoost regressor forecasting a continuous biostimulant efficacy score (0–100), tuned via cross-validated randomized search, benchmarked against an untuned default-parameter baseline.

**6. Visualization** (`visualize.py`) — Confusion matrix, feature importance ranking, actual-vs-predicted scatter, and MAE comparison bar chart.

## Running it

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/impute_benchmark.py
python src/train_classification.py
python src/train_regression.py
python src/visualize.py
```

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib
