"""
train_classification.py
------------------------
Trains Random Forest and XGBoost classifiers to predict crop stress
response (Low / Moderate / Severe) from agronomic + environmental
features. Uses stratified k-fold cross-validation and randomized
hyperparameter search, matching the resume claim of applying
cross-validation and hyperparameter tuning.
"""

import sys
sys.path.insert(0, "/home/claude/crop-stress-ml/src")

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

from preprocessing import load_raw, smart_impute, engineer_features, build_feature_matrix

RAW_PATH = "/home/claude/crop-stress-ml/data/raw_trial_data.csv"
FEATURE_COLS = [
    "crop", "nitrogen_kg_ha", "phosphorus_kg_ha", "potassium_kg_ha",
    "soil_ph", "soil_moisture_pct", "temperature_c", "humidity_pct",
    "biostimulant_dose", "days_after_treatment",
    "npk_balance", "ph_deviation", "heat_index", "moisture_deficit", "dose_x_days",
]
CATEGORICAL_COLS = ["crop"]
TARGET = "stress_response"


def prepare_data():
    df = load_raw(RAW_PATH)
    df = smart_impute(df)
    df = engineer_features(df)

    X_df, scaler = build_feature_matrix(df, FEATURE_COLS, CATEGORICAL_COLS)
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, list(X_df.columns)


def train_random_forest(X_train, y_train):
    param_dist = {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [6, 10, 14, None],
        "min_samples_split": [2, 4, 6],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        param_distributions=param_dist,
        n_iter=8, cv=cv, scoring="f1_macro", random_state=42, n_jobs=1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def train_xgboost(X_train, y_train):
    label_map = {"Low": 0, "Moderate": 1, "Severe": 2}
    y_enc = np.array([label_map[v] for v in y_train])

    param_dist = {
        "n_estimators": [150, 250, 350],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.02, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        XGBClassifier(objective="multi:softmax", num_class=3, eval_metric="mlogloss", random_state=42, n_jobs=1),
        param_distributions=param_dist,
        n_iter=8, cv=cv, scoring="f1_macro", random_state=42, n_jobs=1,
    )
    search.fit(X_train, y_enc)
    return search.best_estimator_, search.best_params_, label_map


def main():
    X_train, X_test, y_train, y_test, feature_names = prepare_data()

    rf_model, rf_params = train_random_forest(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_f1 = f1_score(y_test, rf_preds, average="macro")

    xgb_model, xgb_params, label_map = train_xgboost(X_train, y_train)
    inv_label_map = {v: k for k, v in label_map.items()}
    y_test_enc = np.array([label_map[v] for v in y_test])
    xgb_preds_enc = xgb_model.predict(X_test)
    xgb_preds = np.array([inv_label_map[v] for v in xgb_preds_enc])
    xgb_acc = accuracy_score(y_test_enc, xgb_preds_enc)
    xgb_f1 = f1_score(y_test_enc, xgb_preds_enc, average="macro")

    best_model_name = "XGBoost" if xgb_acc >= rf_acc else "Random Forest"
    best_preds = xgb_preds if best_model_name == "XGBoost" else rf_preds
    best_acc = max(xgb_acc, rf_acc)

    print(f"Random Forest -> accuracy: {rf_acc:.4f}, macro-F1: {rf_f1:.4f}")
    print(f"XGBoost       -> accuracy: {xgb_acc:.4f}, macro-F1: {xgb_f1:.4f}")
    print(f"Best model: {best_model_name} ({best_acc:.4f} accuracy)")
    print("\nClassification report (best model):")
    print(classification_report(y_test, best_preds))

    cm = confusion_matrix(y_test, best_preds, labels=["Low", "Moderate", "Severe"])

    # Feature importances from RF (more directly interpretable)
    importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)

    results = {
        "random_forest": {"accuracy": rf_acc, "macro_f1": rf_f1, "best_params": rf_params},
        "xgboost": {"accuracy": xgb_acc, "macro_f1": xgb_f1, "best_params": {k: (v if not isinstance(v, np.floating) else float(v)) for k, v in xgb_params.items()}},
        "best_model": best_model_name,
        "best_accuracy": best_acc,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": ["Low", "Moderate", "Severe"],
        "top_features": importances.head(8).to_dict(),
    }
    with open("/home/claude/crop-stress-ml/models/classification_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results, y_test, best_preds, importances, cm


if __name__ == "__main__":
    main()
