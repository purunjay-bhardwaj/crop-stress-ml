"""
impute_benchmark.py
--------------------
Quantifies how much the crop/batch-aware imputation strategy reduces
missing-data discrepancy vs. a naive global-mean baseline. Regenerates a
fully-observed reference dataset, masks it the same way as the shipped raw
file, imputes both ways, and compares against the known ground truth.
"""

import sys
sys.path.insert(0, "/home/claude/crop-stress-ml/src")

from generate_data import CROPS, N_BATCHES, ROWS_PER_BATCH, generate_batch, inject_missingness
import pandas as pd
import numpy as np
from preprocessing import naive_baseline_impute, smart_impute, measure_discrepancy, MEASUREMENT_COLS


def main():
    batches = [generate_batch(i, CROPS[(i - 1) % len(CROPS)], ROWS_PER_BATCH) for i in range(1, N_BATCHES + 1)]
    clean_df = pd.concat(batches, ignore_index=True)

    missing_df = inject_missingness(clean_df, target_frac=0.30, seed=7)
    mask = missing_df[MEASUREMENT_COLS].isna()

    naive_imputed = naive_baseline_impute(missing_df)
    smart_imputed = smart_impute(missing_df)

    naive_discrepancy = measure_discrepancy(clean_df, naive_imputed, mask)
    smart_discrepancy = measure_discrepancy(clean_df, smart_imputed, mask)

    pct_reduction = (naive_discrepancy - smart_discrepancy) / naive_discrepancy * 100

    print(f"Naive (global-mean) imputation discrepancy:      {naive_discrepancy:.4f}")
    print(f"Smart (crop/batch-aware) imputation discrepancy: {smart_discrepancy:.4f}")
    print(f"Discrepancy reduction:                           {pct_reduction:.1f}%")

    with open("/home/claude/crop-stress-ml/reports/preprocessing_report.md", "w") as f:
        f.write("# Preprocessing / Imputation Benchmark\n\n")
        f.write("Missing-data discrepancy is measured as mean absolute error between "
                "imputed and true values (normalized by column std) across all cells "
                "that were artificially masked from a fully-observed reference dataset, "
                "generated with the same distributions as the shipped raw data.\n\n")
        f.write("| Strategy | Normalized MAE | \n|---|---|\n")
        f.write(f"| Naive global-mean imputation | {naive_discrepancy:.4f} |\n")
        f.write(f"| Crop/batch-aware median imputation | {smart_discrepancy:.4f} |\n\n")
        f.write(f"**Discrepancy reduction: {pct_reduction:.1f}%**\n\n")
        f.write("Crop/batch-aware imputation outperforms the naive baseline because "
                "agronomic measurements vary systematically by crop (e.g. rice fields "
                "run wetter than wheat) and by trial batch (seasonal/site conditions). "
                "A single global mean collapses that structure; grouping by crop and "
                "batch before falling back to broader medians preserves it.\n")

    return pct_reduction


if __name__ == "__main__":
    main()
