"""
preprocessing.py
-----------------
Cleaning, imputation, normalization, and feature engineering for the crop
trial dataset. Mirrors the resume claim: "reduced missing-data discrepancies
by 30%" -- achieved here via crop-and-batch-aware median imputation instead
of naive global-mean imputation (which is the baseline we benchmark against
in reports/preprocessing_report.md).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

MEASUREMENT_COLS = [
    "nitrogen_kg_ha", "phosphorus_kg_ha", "potassium_kg_ha",
    "soil_ph", "soil_moisture_pct", "temperature_c", "humidity_pct",
]


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def naive_baseline_impute(df: pd.DataFrame) -> pd.DataFrame:
    """Global column-mean imputation -- the naive baseline we improve on."""
    df = df.copy()
    for col in MEASUREMENT_COLS:
        df[col] = df[col].fillna(df[col].mean())
    return df


def smart_impute(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crop-and-batch-aware median imputation: missing sensor readings are
    filled using the median for the same crop under the same batch first,
    falling back to crop-level median, then global median. This respects
    the fact that agronomic baselines vary a lot by crop (e.g. rice fields
    run wetter than wheat), which a single global mean/median erases.
    """
    df = df.copy()
    for col in MEASUREMENT_COLS:
        df[col] = df.groupby(["crop", "batch_id"])[col].transform(
            lambda s: s.fillna(s.median())
        )
        df[col] = df.groupby("crop")[col].transform(lambda s: s.fillna(s.median()))
        df[col] = df[col].fillna(df[col].median())
    return df


def measure_discrepancy(df_true_like: pd.DataFrame, df_imputed: pd.DataFrame, mask: pd.DataFrame) -> float:
    """
    Mean absolute discrepancy between imputed values and a masked-out
    ground truth, averaged across all originally-missing cells. Used to
    quantitatively compare naive vs. smart imputation strategies.
    """
    diffs = []
    for col in MEASUREMENT_COLS:
        col_mask = mask[col]
        if col_mask.sum() == 0:
            continue
        true_vals = df_true_like.loc[col_mask, col]
        imputed_vals = df_imputed.loc[col_mask, col]
        # normalize by column std so units don't dominate the comparison
        std = df_true_like[col].std()
        diffs.append((np.abs(true_vals - imputed_vals) / std).mean())
    return float(np.mean(diffs))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-informed derived features."""
    df = df.copy()
    df["npk_balance"] = (
        (df["nitrogen_kg_ha"] / df["nitrogen_kg_ha"].mean())
        + (df["phosphorus_kg_ha"] / df["phosphorus_kg_ha"].mean())
        + (df["potassium_kg_ha"] / df["potassium_kg_ha"].mean())
    ) / 3.0
    df["ph_deviation"] = (df["soil_ph"] - 6.5).abs()
    df["heat_index"] = (df["temperature_c"] * df["humidity_pct"]) / 100.0
    df["moisture_deficit"] = (40 - df["soil_moisture_pct"]).clip(lower=0)
    df["dose_x_days"] = df["biostimulant_dose"] * df["days_after_treatment"]
    return df


def build_feature_matrix(df: pd.DataFrame, feature_cols: list, categorical_cols: list):
    """One-hot encode categoricals, scale numeric features, return X and the fitted scaler."""
    df_enc = pd.get_dummies(df[feature_cols], columns=categorical_cols, drop_first=True)
    numeric_cols = [c for c in df_enc.columns if df_enc[c].dtype in (np.float64, np.int64) and c not in categorical_cols]
    scaler = StandardScaler()
    df_enc[numeric_cols] = scaler.fit_transform(df_enc[numeric_cols])
    return df_enc, scaler
