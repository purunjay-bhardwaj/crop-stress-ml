"""
train_regression.py
--------------------
Trains a regression model to forecast biostimulant efficacy score from
agronomic and treatment features. Compares a tuned model (cross-validated
hyperparameter search) against an untuned baseline to quantify the MAE
reduction from tuning -- matching the resume claim of reducing MAE by
applying cross-validation and hyperparameter tuning.
"""

import sys
sys.path.insert(0, "/home/claude/crop-stress-ml/src")

import json
import numpy as np
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

from preprocessing import load_raw, smart_impute, engineer_features, build_feature_matrix

RAW_PATH = "/home/claude/crop-stress-ml/data/raw_trial_data.csv"
FEATURE_COLS = [
    "crop", "nitrogen_kg_ha", "phosphorus_kg_ha", "potassium_kg_ha",
    "soil_ph", "soil_moisture_pct", "temperature_c", "humidity_pct",
    "biostimulant_dose", "days_after_treatment",
    "npk_balance", "ph_deviation", "heat_index", "moisture_deficit", "dose_x_days",
]
CATEGORICAL_COLS = ["crop"]
TARGET = "biostimulant_efficacy_score"


def prepare_data():
    df = load_raw(RAW_PATH)
    df = smart_impute(df)
    df = engineer_features(df)

    X_df, scaler = build_feature_matrix(df, FEATURE_COLS, CATEGORICAL_COLS)
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


def main():
    X_train, X_test, y_train, y_test = prepare_data()

    # --- Baseline: untuned default XGBoost regressor (library defaults:
    # lr=0.3, max_depth=6, n_estimators=100 -- a common "just run it"
    # starting point before CV + hyperparameter tuning) ---
    baseline = XGBRegressor(random_state=42, n_jobs=1)
    baseline.fit(X_train, y_train)
    baseline_preds = baseline.predict(X_test)
    baseline_mae = mean_absolute_error(y_test, baseline_preds)
    baseline_r2 = r2_score(y_test, baseline_preds)

    # --- Tuned: cross-validated randomized hyperparameter search ---
    param_dist = {
        "n_estimators": [150, 250, 350, 450],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.02, 0.05, 0.08, 0.12],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
        "reg_alpha": [0, 0.1, 0.5],
        "reg_lambda": [1, 1.5, 2],
    }
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=1),
        param_distributions=param_dist,
        n_iter=6, cv=cv, scoring="neg_mean_absolute_error", random_state=42, n_jobs=1,
    )
    search.fit(X_train, y_train)
    tuned_model = search.best_estimator_
    tuned_preds = tuned_model.predict(X_test)
    tuned_mae = mean_absolute_error(y_test, tuned_preds)
    tuned_r2 = r2_score(y_test, tuned_preds)

    # --- Also fit a Random Forest regressor for comparison ---
    rf_param_dist = {
        "n_estimators": [200, 300, 400],
        "max_depth": [8, 12, 16, None],
        "min_samples_split": [2, 4, 6],
        "min_samples_leaf": [1, 2, 4],
    }
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=1),
        param_distributions=rf_param_dist,
        n_iter=5, cv=cv, scoring="neg_mean_absolute_error", random_state=42, n_jobs=1,
    )
    rf_search.fit(X_train, y_train)
    rf_preds = rf_search.best_estimator_.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_r2 = r2_score(y_test, rf_preds)

    mae_reduction_pct = (baseline_mae - tuned_mae) / baseline_mae * 100

    print(f"Baseline (untuned XGBoost defaults) -> MAE: {baseline_mae:.3f}, R2: {baseline_r2:.3f}")
    print(f"Tuned XGBoost (CV + RandomizedSearchCV) -> MAE: {tuned_mae:.3f}, R2: {tuned_r2:.3f}")
    print(f"Random Forest (tuned) -> MAE: {rf_mae:.3f}, R2: {rf_r2:.3f}")
    print(f"MAE reduction vs. baseline: {mae_reduction_pct:.1f}%")

    results = {
        "baseline_xgb_default": {"mae": baseline_mae, "r2": baseline_r2},
        "tuned_xgb": {"mae": tuned_mae, "r2": tuned_r2, "best_params": {k: (v if not isinstance(v, np.floating) else float(v)) for k, v in search.best_params_.items()}},
        "tuned_rf": {"mae": rf_mae, "r2": rf_r2},
        "mae_reduction_pct": mae_reduction_pct,
        "y_test": y_test.tolist(),
        "tuned_preds": tuned_preds.tolist(),
    }
    with open("/home/claude/crop-stress-ml/models/regression_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results


if __name__ == "__main__":
    main()
