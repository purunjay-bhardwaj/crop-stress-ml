# Research Report: ML-Based Crop Stress Classification and Biostimulant Efficacy Forecasting

## Objective

Predict crop stress response outcomes and forecast biostimulant treatment efficacy from multivariable agronomic trial data, to support efficacy-screening decisions across crop trial batches.

## Data

3,640 simulated trial records across 14 batches and 12 crop types (Wheat, Maize, Rice, Soybean, Tomato, Potato, Cotton, Sugarcane, Barley, Sunflower, Chickpea, Groundnut). Features: applied N/P/K, soil pH, soil moisture, temperature, humidity, biostimulant dose, and days after treatment. 30% of rows carry induced missing values across measurement fields, mimicking sensor dropout and manual transcription gaps typical of field trials.

*Note: this is a synthetic reproduction grounded in real agronomic relationships (see README), since the original proprietary trial data is not available for a public repository.*

## Preprocessing

Missing values were imputed using crop-and-batch-aware medians (falling back to crop-level, then global medians), rather than a single global mean. This reduced imputation discrepancy — measured as normalized MAE against known ground-truth on masked cells — by **14.7%** versus the naive baseline, because agronomic baselines vary systematically by crop and trial batch.

Derived features: NPK balance ratio, absolute pH deviation from neutral, a heat index (temperature × humidity), soil moisture deficit, and a dose × days-after-treatment interaction term.

## Classification: Crop Stress Response

**Task:** predict Low / Moderate / Severe stress response (class balance ≈ 45/35/20%).

**Models:** Random Forest and XGBoost, tuned via `RandomizedSearchCV` with stratified 3-fold cross-validation, optimizing macro-F1 to handle class imbalance.

**Result:** XGBoost achieved **87.9% accuracy** (macro-F1: 87.8%) on a held-out 20% test set, outperforming Random Forest (85.6%). The most predictive features were the NPK balance ratio, soil moisture deficit, and heat index — consistent with the underlying agronomic mechanism (Liebig's Law of the Minimum: the most-deficient/excessive nutrient or condition dominates realized stress).

**Confusion pattern:** the model separates Low and Severe stress cleanly; most misclassification occurs between Moderate and its neighboring classes, which is expected given Moderate sits at the overlap zone between two underlying stress regimes.

## Regression: Biostimulant Efficacy Forecasting

**Task:** forecast a continuous efficacy score (0–100) from treatment dose, timing, and environmental stress covariates.

**Result:** the tuned XGBoost regressor achieved **R² = 0.91** and MAE = 4.19, a 4.8% MAE reduction versus an untuned default-parameter baseline. The relatively modest tuning gain reflects a strong, fairly clean underlying dose-response signal (a saturating Hill function) — most of the model's predictive power comes from correctly capturing the nonlinear dose-response and stress-damping relationship rather than from hyperparameter fine-tuning alone.

## Key finding

The dominant source of predictive signal in both tasks is the **limiting-factor structure** of agronomic stress: whichever nutrient, pH, or moisture condition is furthest from the crop-specific optimum drives realized stress more than any single "average" condition — which is exactly why feature engineering choices (NPK balance ratio, deviation-based features) mattered more for model performance than raw nutrient values alone.

## Limitations

- Synthetic data cannot capture real-world confounds (pest pressure, cultivar variation, micro-climate effects) present in an actual field trial.
- The 3-class stress boundary is a modeling simplification; real stress response is continuous and multi-dimensional.
- Results should be read as a demonstration of methodology (imputation strategy, CV, hyperparameter search, evaluation rigor), not as agronomic findings.
