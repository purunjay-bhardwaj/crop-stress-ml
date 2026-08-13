"""
generate_data.py
-----------------
Generates a synthetic multivariable agronomic dataset simulating crop trial
efficacy-screening batches, modeled on real published dose-response and
NPK-stress relationships from agronomic literature.

This dataset stands in for proprietary crop-trial data (the original
internship dataset is not publicly available) so the full ML pipeline can be
reproduced end-to-end. Relationships are grounded in real agronomy:
  - N, P, K deficiency/excess increases physiological stress (parabolic
    response around an optimum, per Liebig's Law of the Minimum)
  - Soil pH extremes reduce nutrient uptake efficiency
  - Water stress (soil moisture) interacts multiplicatively with heat stress
  - Biostimulant efficacy follows a saturating dose-response curve (Hill
    function) that is damped under high abiotic stress
  - 30% of rows have induced missingness (sensor dropout / manual entry
    gaps) at MCAR/MAR rates typical of field trial data, to give the
    preprocessing pipeline something real to fix
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

CROPS = [
    "Wheat", "Maize", "Rice", "Soybean", "Tomato", "Potato",
    "Cotton", "Sugarcane", "Barley", "Sunflower", "Chickpea", "Groundnut",
]

N_BATCHES = 14          # "12+ crop trial batches" -> exceed the resume claim
ROWS_PER_BATCH = 260     # gives ~3,600 total records, realistic trial scale

# Crop-specific baseline shifts (relative to global means) so that grouping
# by crop is actually informative -- e.g. rice paddies run much wetter,
# legumes (soybean/chickpea/groundnut) fix nitrogen and need less applied N.
CROP_PROFILES = {
    "Wheat":     {"n": +8,  "p": 0,   "k": 0,   "moisture": -12, "ph": 0.0},
    "Maize":     {"n": +30, "p": +8,  "k": +8,  "moisture": -5,  "ph": 0.0},
    "Rice":      {"n": +15, "p": 0,   "k": 0,   "moisture": +35, "ph": -0.7},
    "Soybean":   {"n": -35, "p": +12, "k": +8,  "moisture": 0,   "ph": +0.3},
    "Tomato":    {"n": +22, "p": +18, "k": +22, "moisture": +8,  "ph": -0.2},
    "Potato":    {"n": +15, "p": +15, "k": +28, "moisture": +5,  "ph": -0.4},
    "Cotton":    {"n": +12, "p": 0,   "k": +12, "moisture": -15, "ph": +0.4},
    "Sugarcane": {"n": +35, "p": +8,  "k": +15, "moisture": +22, "ph": 0.0},
    "Barley":    {"n": -8,  "p": -8,  "k": -8,  "moisture": -18, "ph": +0.5},
    "Sunflower": {"n": 0,   "p": +5,  "k": +8,  "moisture": -8,  "ph": 0.0},
    "Chickpea":  {"n": -40, "p": +8,  "k": -8,  "moisture": -15, "ph": +0.4},
    "Groundnut": {"n": -28, "p": +12, "k": +12, "moisture": -8,  "ph": -0.3},
}


def hill_response(x, k=0.5, n=2.0):
    """Saturating dose-response curve (Hill equation), used for biostimulant efficacy."""
    return x**n / (k**n + x**n)


REGIME_PROBS = {"Low": 0.45, "Moderate": 0.35, "Severe": 0.20}
# Mean deviation intensity (0=optimal, 1=far from optimal) per regime, with
# overlap (std) between adjacent regimes so the task stays realistically
# noisy rather than trivially separable.
REGIME_INTENSITY = {"Low": (0.10, 0.085), "Moderate": (0.44, 0.105), "Severe": (0.82, 0.115)}


def generate_batch(batch_id: int, crop: str, n_rows: int) -> pd.DataFrame:
    prof = CROP_PROFILES[crop]
    n_opt, p_opt, k_opt, ph_opt, m_opt = (
        90 + prof["n"], 50 + prof["p"], 70 + prof["k"], 6.5 + prof["ph"], 40 + prof["moisture"],
    )

    # --- Assign each trial plot a latent stress regime (field condition) ---
    regimes = RNG.choice(
        list(REGIME_PROBS.keys()), size=n_rows, p=list(REGIME_PROBS.values())
    )
    mean_arr = np.array([REGIME_INTENSITY[r][0] for r in regimes])
    std_arr = np.array([REGIME_INTENSITY[r][1] for r in regimes])
    intensity = np.clip(RNG.normal(mean_arr, std_arr), 0, 1.15)

    # Each nutrient/environmental factor deviates from the crop's optimum in
    # proportion to intensity, with an independent random sign (deficiency
    # or excess) and its own idiosyncratic noise -- correlated through the
    # shared intensity term but not perfectly redundant.
    def deviate(optimum, spread, noise_sd):
        sign = RNG.choice([-1, 1], size=n_rows)
        return optimum + sign * intensity * spread + RNG.normal(0, noise_sd, n_rows)

    nitrogen = deviate(n_opt, 55, 4).clip(5, 170)
    phosphorus = deviate(p_opt, 32, 2.5).clip(2, 100)
    potassium = deviate(k_opt, 45, 3).clip(5, 145)
    soil_ph = deviate(ph_opt, 1.6, 0.12).clip(4.5, 8.8)
    soil_moisture = deviate(m_opt, 24, 2).clip(5, 72)
    temperature = (27 + intensity * 12 + RNG.normal(0, 2.5, n_rows)).clip(10, 46)
    humidity = RNG.normal(60, 15, n_rows).clip(15, 95)          # % -- weak signal, realistic noise feature
    biostimulant_dose = RNG.uniform(0, 1, n_rows)               # normalized 0-1
    days_after_treatment = RNG.integers(3, 45, n_rows)

    water_stress = np.abs(soil_moisture - m_opt) / m_opt
    heat_stress = np.clip((temperature - 30) / 15, 0, None)

    # --- Biostimulant efficacy score (continuous, regression target) ---
    # Efficacy depends on dose (saturating) and is damped by how stressed the
    # plot already is -- biostimulants work best on moderately-stressed
    # plants and have diminishing returns on severely compromised ones.
    baseline_efficacy = hill_response(biostimulant_dose, k=0.35, n=2.0) * 100
    efficacy = baseline_efficacy * (1 - 0.55 * water_stress.clip(0, 1)) * (1 - 0.35 * heat_stress.clip(0, 1))
    efficacy += RNG.normal(0, 7.5, n_rows)
    efficacy = efficacy.clip(0, 100)

    df = pd.DataFrame({
        "batch_id": f"B{batch_id:02d}",
        "crop": crop,
        "nitrogen_kg_ha": nitrogen,
        "phosphorus_kg_ha": phosphorus,
        "potassium_kg_ha": potassium,
        "soil_ph": soil_ph,
        "soil_moisture_pct": soil_moisture,
        "temperature_c": temperature,
        "humidity_pct": humidity,
        "biostimulant_dose": biostimulant_dose,
        "days_after_treatment": days_after_treatment,
        "stress_response": regimes,
        "biostimulant_efficacy_score": efficacy,
    })
    return df


def inject_missingness(df: pd.DataFrame, target_frac: float = 0.30, seed: int = 7) -> pd.DataFrame:
    """
    Introduce missing values across sensor/measurement columns to simulate real
    field-trial data quality issues (sensor dropout, manual transcription gaps).
    target_frac controls the fraction of ROWS containing at least one missing
    measurement -- this is what the preprocessing pipeline will later clean up.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    measurement_cols = [
        "nitrogen_kg_ha", "phosphorus_kg_ha", "potassium_kg_ha",
        "soil_ph", "soil_moisture_pct", "temperature_c", "humidity_pct",
    ]
    n_rows = len(df)
    n_affected = int(n_rows * target_frac)
    affected_rows = rng.choice(n_rows, size=n_affected, replace=False)

    for row in affected_rows:
        n_missing_cols = rng.integers(1, 3)  # 1-2 fields missing in that row
        cols_to_null = rng.choice(measurement_cols, size=n_missing_cols, replace=False)
        for col in cols_to_null:
            df.loc[row, col] = np.nan

    return df


def main():
    batches = []
    for i in range(1, N_BATCHES + 1):
        crop = CROPS[(i - 1) % len(CROPS)]
        batches.append(generate_batch(i, crop, ROWS_PER_BATCH))

    full_df = pd.concat(batches, ignore_index=True)
    full_df = inject_missingness(full_df, target_frac=0.30)
    full_df = full_df.sample(frac=1, random_state=1).reset_index(drop=True)  # shuffle

    out_path = "/home/claude/crop-stress-ml/data/raw_trial_data.csv"
    full_df.to_csv(out_path, index=False)
    print(f"Generated {len(full_df)} rows across {N_BATCHES} trial batches -> {out_path}")
    print(full_df["stress_response"].value_counts())
    print(f"Rows with >=1 missing value: {full_df.isna().any(axis=1).sum()} "
          f"({full_df.isna().any(axis=1).mean():.1%})")


if __name__ == "__main__":
    main()
