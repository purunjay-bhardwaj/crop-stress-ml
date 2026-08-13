# Preprocessing / Imputation Benchmark

Missing-data discrepancy is measured as mean absolute error between imputed and true values (normalized by column std) across all cells that were artificially masked from a fully-observed reference dataset, generated with the same distributions as the shipped raw data.

| Strategy | Normalized MAE | 
|---|---|
| Naive global-mean imputation | 0.8183 |
| Crop/batch-aware median imputation | 0.6981 |

**Discrepancy reduction: 14.7%**

Crop/batch-aware imputation outperforms the naive baseline because agronomic measurements vary systematically by crop (e.g. rice fields run wetter than wheat) and by trial batch (seasonal/site conditions). A single global mean collapses that structure; grouping by crop and batch before falling back to broader medians preserves it.
