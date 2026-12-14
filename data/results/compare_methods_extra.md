# Experiment 5.1: extra checks

Generated on 2026-12-08T13:06:09; iForest with psi = 256, 10 runs (seeds 42 to 51).

## AUC of iForest by number of trees t (Figure 5 of the paper)

| Dataset | t = 1 | t = 2 | t = 5 | t = 10 | t = 20 | t = 50 | t = 100 | Within 0.01 of t = 100 from |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arrhythmia | 0.634 ± 0.070 | 0.692 ± 0.060 | 0.757 ± 0.037 | 0.791 ± 0.025 | 0.790 ± 0.026 | 0.807 ± 0.012 | 0.809 ± 0.011 | t = 36 |
| Satellite | 0.626 ± 0.085 | 0.652 ± 0.070 | 0.679 ± 0.059 | 0.706 ± 0.046 | 0.708 ± 0.030 | 0.709 ± 0.026 | 0.708 ± 0.015 | t = 8 |

## kNN with a larger neighbourhood (paper: ORCA with k = 150)

| Dataset | k | AUC | Time (s) | ORCA k = 5 (paper) |
|---|---:|---:|---:|---:|
| Http | 5 | 0.230 | 15.4 | 0.36 |
| Http | 150 | 0.056 | 66.4 | 0.36 |
| Mulcross | 5 | 0.002 | 13.4 | 0.33 |
| Mulcross | 150 | 0.000 | 44.3 | 0.33 |
