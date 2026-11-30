# Experiment 5.1: comparison with ORCA, LOF and RF

Generated on 2026-11-30T22:39:14 with 10 run(s) for randomized methods.

## AUC

| Dataset | Method | n | AUC (ours) | AUC (paper) | Difference | Relative difference |
|---|---|---:|---:|---:|---:|---:|
| Http | iForest (this repository) | 567498 | 1.000 ± 0.000 | 1.00 | -0.000 | -0.0% |
| Http | iForest (scikit-learn) | 567498 | 1.000 ± 0.000 | 1.00 | -0.000 | -0.0% |
| Http | kNN distance (ORCA substitute) | 567498 | 0.230 | 0.36 | -0.130 | -36.0% |
| Http | LOF | 567498 | 0.362 | NA | NA | NA |
| ForestCover | iForest (this repository) | 286048 | 0.876 ± 0.020 | 0.88 | -0.004 | -0.4% |
| ForestCover | iForest (scikit-learn) | 286048 | 0.882 ± 0.023 | 0.88 | +0.002 | +0.3% |
| ForestCover | kNN distance (ORCA substitute) | 286048 | 0.832 | 0.83 | +0.002 | +0.2% |
| ForestCover | LOF | 286048 | 0.567 | NA | NA | NA |
| Mulcross | iForest (this repository) | 262144 | 0.965 ± 0.008 | 0.97 | -0.005 | -0.5% |
| Mulcross | iForest (scikit-learn) | 262144 | 0.960 ± 0.010 | 0.97 | -0.010 | -1.0% |
| Mulcross | kNN distance (ORCA substitute) | 262144 | 0.002 | 0.33 | -0.328 | -99.4% |
| Mulcross | LOF | 262144 | 0.585 | NA | NA | NA |
| Smtp | iForest (this repository) | 95156 | 0.905 ± 0.009 | 0.88 | +0.025 | +2.8% |
| Smtp | iForest (scikit-learn) | 95156 | 0.906 ± 0.005 | 0.88 | +0.026 | +3.0% |
| Smtp | kNN distance (ORCA substitute) | 95156 | 0.862 | 0.80 | +0.062 | +7.8% |
| Smtp | LOF | 95156 | 0.491 | NA | NA | NA |
| Shuttle | iForest (this repository) | 49097 | 0.997 ± 0.001 | 1.00 | -0.003 | -0.3% |
| Shuttle | iForest (scikit-learn) | 49097 | 0.997 ± 0.001 | 1.00 | -0.003 | -0.3% |
| Shuttle | kNN distance (ORCA substitute) | 49097 | 0.698 | 0.60 | +0.098 | +16.3% |
| Shuttle | LOF | 49097 | 0.552 | 0.55 | +0.002 | +0.4% |
| Mammography | iForest (this repository) | 11183 | 0.860 ± 0.008 | 0.86 | -0.000 | -0.0% |
| Mammography | iForest (scikit-learn) | 11183 | 0.857 ± 0.007 | 0.86 | -0.003 | -0.4% |
| Mammography | kNN distance (ORCA substitute) | 11183 | 0.833 | 0.77 | +0.063 | +8.2% |
| Mammography | LOF | 11183 | 0.671 | 0.67 | +0.001 | +0.1% |
| Annthyroid | iForest (this repository) | 7200 | 0.812 ± 0.016 | 0.82 | -0.008 | -1.0% |
| Annthyroid | iForest (scikit-learn) | 7200 | 0.814 ± 0.021 | 0.82 | -0.006 | -0.7% |
| Annthyroid | kNN distance (ORCA substitute) | 7200 | 0.767 | 0.68 | +0.087 | +12.7% |
| Annthyroid | LOF | 7200 | 0.724 | 0.72 | +0.004 | +0.6% |
| Satellite | iForest (this repository) | 6435 | 0.708 ± 0.015 | 0.71 | -0.002 | -0.3% |
| Satellite | iForest (scikit-learn) | 6435 | 0.712 ± 0.020 | 0.71 | +0.002 | +0.2% |
| Satellite | kNN distance (ORCA substitute) | 6435 | 0.661 | 0.65 | +0.011 | +1.8% |
| Satellite | LOF | 6435 | 0.522 | 0.52 | +0.002 | +0.4% |
| Pima | iForest (this repository) | 768 | 0.678 ± 0.011 | 0.67 | +0.008 | +1.2% |
| Pima | iForest (scikit-learn) | 768 | 0.669 ± 0.012 | 0.67 | -0.001 | -0.1% |
| Pima | kNN distance (ORCA substitute) | 768 | 0.612 | 0.71 | -0.098 | -13.9% |
| Pima | LOF | 768 | 0.494 | 0.49 | +0.004 | +0.8% |
| Pima | RF proximity | 768 | 0.682 ± 0.014 | 0.65 | +0.032 | +5.0% |
| Breastw | iForest (this repository) | 683 | 0.987 ± 0.001 | 0.99 | -0.003 | -0.3% |
| Breastw | iForest (scikit-learn) | 683 | 0.987 ± 0.001 | 0.99 | -0.003 | -0.3% |
| Breastw | kNN distance (ORCA substitute) | 683 | 0.976 | 0.98 | -0.004 | -0.4% |
| Breastw | LOF | 683 | 0.421 | 0.37 | +0.051 | +13.8% |
| Breastw | RF proximity | 683 | 0.970 ± 0.002 | 0.97 | -0.000 | -0.0% |
| Arrhythmia | iForest (this repository) | 452 | 0.809 ± 0.011 | 0.80 | +0.009 | +1.2% |
| Arrhythmia | iForest (scikit-learn) | 452 | 0.799 ± 0.011 | 0.80 | -0.001 | -0.2% |
| Arrhythmia | kNN distance (ORCA substitute) | 452 | 0.795 | 0.78 | +0.015 | +2.0% |
| Arrhythmia | LOF | 452 | 0.732 | 0.73 | +0.002 | +0.3% |
| Arrhythmia | RF proximity | 452 | 0.603 ± 0.021 | 0.60 | +0.003 | +0.6% |
| Ionosphere | iForest (this repository) | 351 | 0.849 ± 0.004 | 0.85 | -0.001 | -0.1% |
| Ionosphere | iForest (scikit-learn) | 351 | 0.851 ± 0.003 | 0.85 | +0.001 | +0.1% |
| Ionosphere | kNN distance (ORCA substitute) | 351 | 0.926 | 0.92 | +0.006 | +0.7% |
| Ionosphere | LOF | 351 | 0.899 | 0.89 | +0.009 | +1.0% |
| Ionosphere | RF proximity | 351 | 0.870 ± 0.011 | 0.85 | +0.019 | +2.3% |

## Processing time (seconds)

| Dataset | Method | Time (ours) | Time (paper) | Ratio to iForest (ours) | Ratio to iForest (paper) |
|---|---|---:|---:|---:|---:|
| Http | iForest (this repository) | 4.931 | 15.58 | 1.00 | 1.00 |
| Http | iForest (scikit-learn) | 2.897 | 15.58 | 0.59 | 1.00 |
| Http | kNN distance (ORCA substitute) | 6.117 | 9487.47 | 1.24 | 608.95 |
| Http | LOF | 6.942 | NA | 1.41 | NA |
| ForestCover | iForest (this repository) | 2.050 | 16.33 | 1.00 | 1.00 |
| ForestCover | iForest (scikit-learn) | 1.273 | 16.33 | 0.62 | 1.00 |
| ForestCover | kNN distance (ORCA substitute) | 2.754 | 6995.17 | 1.34 | 428.36 |
| ForestCover | LOF | 3.683 | NA | 1.80 | NA |
| Mulcross | iForest (this repository) | 2.515 | 12.52 | 1.00 | 1.00 |
| Mulcross | iForest (scikit-learn) | 1.595 | 12.52 | 0.63 | 1.00 |
| Mulcross | kNN distance (ORCA substitute) | 2.454 | 2512.20 | 0.98 | 200.65 |
| Mulcross | LOF | 3.363 | NA | 1.34 | NA |
| Smtp | iForest (this repository) | 0.843 | 2.72 | 1.00 | 1.00 |
| Smtp | iForest (scikit-learn) | 0.533 | 2.72 | 0.63 | 1.00 |
| Smtp | kNN distance (ORCA substitute) | 0.562 | 267.45 | 0.67 | 98.33 |
| Smtp | LOF | 0.671 | NA | 0.80 | NA |
| Shuttle | iForest (this repository) | 0.475 | 3.13 | 1.00 | 1.00 |
| Shuttle | iForest (scikit-learn) | 0.335 | 3.13 | 0.70 | 1.00 |
| Shuttle | kNN distance (ORCA substitute) | 2.021 | 156.66 | 4.25 | 50.05 |
| Shuttle | LOF | 2.428 | 7489.74 | 5.11 | 2392.89 |
| Mammography | iForest (this repository) | 0.236 | 0.66 | 1.00 | 1.00 |
| Mammography | iForest (scikit-learn) | 0.150 | 0.66 | 0.64 | 1.00 |
| Mammography | kNN distance (ORCA substitute) | 0.202 | 4.49 | 0.85 | 6.80 |
| Mammography | LOF | 0.199 | 14647.00 | 0.84 | 22192.42 |
| Annthyroid | iForest (this repository) | 0.200 | 0.51 | 1.00 | 1.00 |
| Annthyroid | iForest (scikit-learn) | 0.120 | 0.51 | 0.60 | 1.00 |
| Annthyroid | kNN distance (ORCA substitute) | 0.066 | 2.32 | 0.33 | 4.55 |
| Annthyroid | LOF | 0.084 | 72.02 | 0.42 | 141.22 |
| Satellite | iForest (this repository) | 0.274 | 1.63 | 1.00 | 1.00 |
| Satellite | iForest (scikit-learn) | 0.128 | 1.63 | 0.47 | 1.00 |
| Satellite | kNN distance (ORCA substitute) | 0.085 | 8.51 | 0.31 | 5.22 |
| Satellite | LOF | 0.050 | 217.39 | 0.18 | 133.37 |
| Pima | iForest (this repository) | 0.215 | 0.28 | 1.00 | 1.00 |
| Pima | iForest (scikit-learn) | 0.086 | 0.28 | 0.40 | 1.00 |
| Pima | kNN distance (ORCA substitute) | 0.003 | 0.06 | 0.01 | 0.21 |
| Pima | LOF | 0.003 | 1.14 | 0.02 | 4.07 |
| Pima | RF proximity | 0.251 | 4.98 | 1.17 | 17.79 |
| Breastw | iForest (this repository) | 0.242 | 0.28 | 1.00 | 1.00 |
| Breastw | iForest (scikit-learn) | 0.089 | 0.28 | 0.37 | 1.00 |
| Breastw | kNN distance (ORCA substitute) | 0.004 | 0.04 | 0.02 | 0.14 |
| Breastw | LOF | 0.005 | 1.77 | 0.02 | 6.32 |
| Breastw | RF proximity | 0.247 | 3.10 | 1.02 | 11.07 |
| Arrhythmia | iForest (this repository) | 0.196 | 2.98 | 1.00 | 1.00 |
| Arrhythmia | iForest (scikit-learn) | 0.084 | 2.98 | 0.43 | 1.00 |
| Arrhythmia | kNN distance (ORCA substitute) | 0.009 | 0.49 | 0.05 | 0.16 |
| Arrhythmia | LOF | 0.015 | 6.35 | 0.08 | 2.13 |
| Arrhythmia | RF proximity | 0.172 | 2.32 | 0.87 | 0.78 |
| Ionosphere | iForest (this repository) | 0.261 | 0.48 | 1.00 | 1.00 |
| Ionosphere | iForest (scikit-learn) | 0.085 | 0.48 | 0.33 | 1.00 |
| Ionosphere | kNN distance (ORCA substitute) | 0.008 | 0.04 | 0.03 | 0.08 |
| Ionosphere | LOF | 0.004 | 0.64 | 0.02 | 1.33 |
| Ionosphere | RF proximity | 0.178 | 0.83 | 0.68 | 1.73 |
