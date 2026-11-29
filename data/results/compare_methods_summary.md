# Experiment 5.1: comparison with ORCA, LOF and RF

Generated on 2026-11-28T20:00:01 with 10 run(s) for randomized methods.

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
| Http | iForest (this repository) | 11.604 | 15.58 | 1.00 | 1.00 |
| Http | iForest (scikit-learn) | 6.463 | 15.58 | 0.56 | 1.00 |
| Http | kNN distance (ORCA substitute) | 23.440 | 9487.47 | 2.02 | 608.95 |
| Http | LOF | 29.703 | NA | 2.56 | NA |
| ForestCover | iForest (this repository) | 5.210 | 16.33 | 1.00 | 1.00 |
| ForestCover | iForest (scikit-learn) | 3.277 | 16.33 | 0.63 | 1.00 |
| ForestCover | kNN distance (ORCA substitute) | 6.212 | 6995.17 | 1.19 | 428.36 |
| ForestCover | LOF | 9.169 | NA | 1.76 | NA |
| Mulcross | iForest (this repository) | 6.547 | 12.52 | 1.00 | 1.00 |
| Mulcross | iForest (scikit-learn) | 3.599 | 12.52 | 0.55 | 1.00 |
| Mulcross | kNN distance (ORCA substitute) | 7.851 | 2512.20 | 1.20 | 200.65 |
| Mulcross | LOF | 11.905 | NA | 1.82 | NA |
| Smtp | iForest (this repository) | 2.465 | 2.72 | 1.00 | 1.00 |
| Smtp | iForest (scikit-learn) | 0.974 | 2.72 | 0.40 | 1.00 |
| Smtp | kNN distance (ORCA substitute) | 1.186 | 267.45 | 0.48 | 98.33 |
| Smtp | LOF | 1.744 | NA | 0.71 | NA |
| Shuttle | iForest (this repository) | 1.210 | 3.13 | 1.00 | 1.00 |
| Shuttle | iForest (scikit-learn) | 0.930 | 3.13 | 0.77 | 1.00 |
| Shuttle | kNN distance (ORCA substitute) | 6.626 | 156.66 | 5.47 | 50.05 |
| Shuttle | LOF | 10.174 | 7489.74 | 8.41 | 2392.89 |
| Mammography | iForest (this repository) | 1.300 | 0.66 | 1.00 | 1.00 |
| Mammography | iForest (scikit-learn) | 0.370 | 0.66 | 0.28 | 1.00 |
| Mammography | kNN distance (ORCA substitute) | 0.379 | 4.49 | 0.29 | 6.80 |
| Mammography | LOF | 0.749 | 14647.00 | 0.58 | 22192.42 |
| Annthyroid | iForest (this repository) | 0.578 | 0.51 | 1.00 | 1.00 |
| Annthyroid | iForest (scikit-learn) | 0.402 | 0.51 | 0.70 | 1.00 |
| Annthyroid | kNN distance (ORCA substitute) | 0.225 | 2.32 | 0.39 | 4.55 |
| Annthyroid | LOF | 0.290 | 72.02 | 0.50 | 141.22 |
| Satellite | iForest (this repository) | 1.059 | 1.63 | 1.00 | 1.00 |
| Satellite | iForest (scikit-learn) | 0.375 | 1.63 | 0.35 | 1.00 |
| Satellite | kNN distance (ORCA substitute) | 0.487 | 8.51 | 0.46 | 5.22 |
| Satellite | LOF | 0.254 | 217.39 | 0.24 | 133.37 |
| Pima | iForest (this repository) | 0.639 | 0.28 | 1.00 | 1.00 |
| Pima | iForest (scikit-learn) | 0.264 | 0.28 | 0.41 | 1.00 |
| Pima | kNN distance (ORCA substitute) | 0.010 | 0.06 | 0.02 | 0.21 |
| Pima | LOF | 0.010 | 1.14 | 0.02 | 4.07 |
| Pima | RF proximity | 0.645 | 4.98 | 1.01 | 17.79 |
| Breastw | iForest (this repository) | 0.682 | 0.28 | 1.00 | 1.00 |
| Breastw | iForest (scikit-learn) | 0.221 | 0.28 | 0.32 | 1.00 |
| Breastw | kNN distance (ORCA substitute) | 0.008 | 0.04 | 0.01 | 0.14 |
| Breastw | LOF | 0.010 | 1.77 | 0.01 | 6.32 |
| Breastw | RF proximity | 0.870 | 3.10 | 1.27 | 11.07 |
| Arrhythmia | iForest (this repository) | 0.823 | 2.98 | 1.00 | 1.00 |
| Arrhythmia | iForest (scikit-learn) | 0.321 | 2.98 | 0.39 | 1.00 |
| Arrhythmia | kNN distance (ORCA substitute) | 0.012 | 0.49 | 0.01 | 0.16 |
| Arrhythmia | LOF | 0.009 | 6.35 | 0.01 | 2.13 |
| Arrhythmia | RF proximity | 0.558 | 2.32 | 0.68 | 0.78 |
| Ionosphere | iForest (this repository) | 0.900 | 0.48 | 1.00 | 1.00 |
| Ionosphere | iForest (scikit-learn) | 0.284 | 0.48 | 0.32 | 1.00 |
| Ionosphere | kNN distance (ORCA substitute) | 0.003 | 0.04 | 0.00 | 0.08 |
| Ionosphere | LOF | 0.002 | 0.64 | 0.00 | 1.33 |
| Ionosphere | RF proximity | 0.592 | 0.83 | 0.66 | 1.73 |
