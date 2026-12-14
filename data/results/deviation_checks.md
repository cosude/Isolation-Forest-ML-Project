# Deviation checks

## kNN AUC under attribute scaling (Experiment 5.1)

| Dataset | Raw | z-score | Min-max | ORCA (paper) |
|---|---:|---:|---:|---:|
| Http | 0.230 | 0.231 | 0.230 | 0.36 |
| ForestCover | 0.832 | 0.776 | 0.790 | 0.83 |
| Mulcross | 0.002 | 0.002 | 0.002 | 0.33 |
| Smtp | 0.862 | 0.882 | 0.864 | 0.80 |
| Shuttle | 0.698 | 0.631 | 0.625 | 0.60 |
| Mammography | 0.833 | 0.833 | 0.835 | 0.77 |
| Annthyroid | 0.767 | 0.819 | 0.751 | 0.68 |
| Satellite | 0.661 | 0.657 | 0.634 | 0.65 |
| Pima | 0.612 | 0.711 | 0.711 | 0.71 |
| Breastw | 0.976 | 0.977 | 0.976 | 0.98 |
| Arrhythmia | 0.796 | 0.771 | 0.781 | 0.78 |
| Ionosphere | 0.926 | 0.927 | 0.926 | 0.92 |

## Mammography: original attributes (Experiment 5.3)

| Attribute | Std | Excess kurtosis | Single-attribute AUC | In top-2 (of 100 sub-samples) |
|---:|---:|---:|---:|---:|
| 1 | 1.000 | 132.16 | 0.754 | 53 |
| 2 | 1.000 | 11.46 | 0.631 | 19 |
| 3 | 1.000 | 163.27 | 0.567 | 59 |
| 4 | 1.000 | 2.68 | 0.874 | 4 |
| 5 | 1.000 | 68.59 | 0.844 | 65 |
| 6 | 1.000 | -1.81 | 0.839 | 0 |

Highest excess kurtosis among the 506 noise attributes in a sub-sample of 256: mean -0.94, maximum -0.80.

## Annthyroid: original attributes (Experiment 5.3)

| Attribute | Std | Excess kurtosis | Single-attribute AUC | In top-2 (of 100 sub-samples) |
|---:|---:|---:|---:|---:|
| 1 | 0.189 | -0.88 | 0.548 | 0 |
| 2 | 0.023 | 261.77 | 0.989 | 98 |
| 3 | 0.008 | 45.83 | 0.738 | 52 |
| 4 | 0.036 | 11.12 | 0.776 | 15 |
| 5 | 0.019 | 4.89 | 0.543 | 10 |
| 6 | 0.036 | 22.67 | 0.792 | 25 |

Highest excess kurtosis among the 506 noise attributes in a sub-sample of 256: mean -0.94, maximum -0.76.

## Duplicates in Breastw

683 rows, 449 distinct rows, 280 rows belong to groups of identical rows; values range from 1 to 10.
