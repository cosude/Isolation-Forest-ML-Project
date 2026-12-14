# Bonus Experiment 2: Empirical Evidence for Isolation Forest's Weaknesses

Generated on 2026-12-14T00:19:09 with `t=100`, `psi=256`, `lof_k=10`, and 10 run(s) for randomized methods (seeds 42..51).

## Part A (Limitation 2): Multi-Density Local Anomalies & Contamination Sweep

| Density ratio | Contamination | n | Anomalies | iForest AUC-ROC | LOF AUC-ROC | Gap (LOF - iForest) | iForest Recall@k | LOF Recall@k |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2x | 1% | 1010 | 10 | 0.986 ± 0.003 | 0.993 | +0.007 | 0.460 ± 0.151 | 0.400 |
| 2x | 10% | 1111 | 111 | 0.949 ± 0.007 | 0.492 | -0.457 | 0.596 ± 0.044 | 0.027 |
| 2x | 35% | 1538 | 538 | 0.789 ± 0.021 | 0.457 | -0.332 | 0.599 ± 0.029 | 0.340 |
| 5x | 1% | 1010 | 10 | 0.948 ± 0.011 | 0.993 | +0.045 | 0.000 ± 0.000 | 0.400 |
| 5x | 10% | 1111 | 111 | 0.858 ± 0.020 | 0.492 | -0.367 | 0.181 ± 0.054 | 0.027 |
| 5x | 35% | 1538 | 538 | 0.595 ± 0.020 | 0.457 | -0.138 | 0.322 ± 0.028 | 0.340 |
| 10x | 1% | 1010 | 10 | 0.903 ± 0.020 | 0.993 | +0.090 | 0.000 ± 0.000 | 0.400 |
| 10x | 10% | 1111 | 111 | 0.749 ± 0.026 | 0.492 | -0.257 | 0.005 ± 0.010 | 0.027 |
| 10x | 35% | 1538 | 538 | 0.514 ± 0.011 | 0.457 | -0.057 | 0.136 ± 0.042 | 0.340 |

## Part B1 (Limitation 3): Benchmark Noise Sweep

| Dataset | d_orig | d_noise | d_total | Vanilla iForest AUC | Kurtosis iForest (k=d_orig) AUC |
|---|---:|---:|---:|---:|---:|
| Mammography | 6 | 0 | 6 | 0.8598 ± 0.0084 | 0.8576 ± 0.0104 |
| Mammography | 6 | 50 | 56 | 0.7329 ± 0.0224 | 0.8444 ± 0.0043 |
| Mammography | 6 | 200 | 206 | 0.5893 ± 0.0233 | 0.8445 ± 0.0091 |
| Mammography | 6 | 500 | 506 | 0.5607 ± 0.0322 | 0.8459 ± 0.0089 |
| Satellite | 36 | 0 | 36 | 0.7080 ± 0.0150 | 0.7042 ± 0.0221 |
| Satellite | 36 | 50 | 86 | 0.6738 ± 0.0092 | 0.6986 ± 0.0112 |
| Satellite | 36 | 200 | 236 | 0.6502 ± 0.0154 | 0.6991 ± 0.0133 |
| Satellite | 36 | 500 | 536 | 0.5983 ± 0.0299 | 0.6976 ± 0.0204 |

## Part B2 (Limitation 3): Multivariate Correlated Anomalies (Identical N(0,1) Marginals)

| d_noise | d_total | Vanilla iForest AUC | Kurtosis iForest (k=2) AUC | LOF AUC |
|---:|---:|---:|---:|---:|
| 0 | 2 | 0.7490 ± 0.0141 | 0.7556 ± 0.0180 | 0.8915 |
| 10 | 12 | 0.5000 ± 0.0197 | 0.6294 ± 0.0353 | 0.6164 |
| 50 | 52 | 0.4988 ± 0.0303 | 0.5336 ± 0.0244 | 0.5482 |
| 200 | 202 | 0.5134 ± 0.0305 | 0.5311 ± 0.0311 | 0.5013 |
