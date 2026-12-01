# Experiment 5.3: High-Dimensional Data Analysis (Kurtosis Subspace Selection)

Generated on 2026-12-01T18:48:43 with 10 run(s) for randomized methods, `t=100`, `psi=256`, `d_noise=506` (noise seed `12345`), `knn_k=5`.

## Key Findings

- **Mammography**: clean iForest AUC = 0.8598 (0.309 s); peak Kurtosis iForest at k=2: AUC = 0.8457 (1.461 s); unreduced k=512: AUC = 0.5360 (2.399 s); noisy kNN AUC = 0.7948 (2.587 s).
- **Annthyroid**: clean iForest AUC = 0.8118 (0.323 s); peak Kurtosis iForest at k=2: AUC = 0.9617 (1.327 s); unreduced k=512: AUC = 0.5389 (2.078 s); noisy kNN AUC = 0.5256 (1.231 s).

## AUC Comparison

| Dataset | Method | Subspace (k) | n | d_total | AUC | Diff vs Clean iForest |
|---|---|---:|---:|---:|---:|---:|
| Mammography | iForest (clean original) | - | 11183 | 6 | 0.8598 ± 0.0084 | +0.0000 |
| Mammography | iForest + Kurtosis (noisy) | 2 | 11183 | 512 | 0.8457 ± 0.0066 | -0.0141 |
| Mammography | iForest + Kurtosis (noisy) | 4 | 11183 | 512 | 0.8338 ± 0.0085 | -0.0260 |
| Mammography | iForest + Kurtosis (noisy) | 6 | 11183 | 512 | 0.8447 ± 0.0075 | -0.0151 |
| Mammography | iForest + Kurtosis (noisy) | 8 | 11183 | 512 | 0.8455 ± 0.0066 | -0.0143 |
| Mammography | iForest + Kurtosis (noisy) | 16 | 11183 | 512 | 0.8352 ± 0.0141 | -0.0246 |
| Mammography | iForest + Kurtosis (noisy) | 32 | 11183 | 512 | 0.7947 ± 0.0159 | -0.0651 |
| Mammography | iForest + Kurtosis (noisy) | 64 | 11183 | 512 | 0.7230 ± 0.0342 | -0.1368 |
| Mammography | iForest + Kurtosis (noisy) | 128 | 11183 | 512 | 0.6500 ± 0.0528 | -0.2098 |
| Mammography | iForest + Kurtosis (noisy) | 256 | 11183 | 512 | 0.5634 ± 0.0207 | -0.2964 |
| Mammography | iForest + Kurtosis (noisy) | 512 | 11183 | 512 | 0.5360 ± 0.0225 | -0.3238 |
| Mammography | kNN distance (noisy, ORCA substitute) | - | 11183 | 512 | 0.7948 | -0.0650 |
| Annthyroid | iForest (clean original) | - | 7200 | 6 | 0.8118 ± 0.0156 | +0.0000 |
| Annthyroid | iForest + Kurtosis (noisy) | 2 | 7200 | 512 | 0.9617 ± 0.0056 | +0.1499 |
| Annthyroid | iForest + Kurtosis (noisy) | 4 | 7200 | 512 | 0.8708 ± 0.0131 | +0.0590 |
| Annthyroid | iForest + Kurtosis (noisy) | 6 | 7200 | 512 | 0.8338 ± 0.0069 | +0.0220 |
| Annthyroid | iForest + Kurtosis (noisy) | 8 | 7200 | 512 | 0.8239 ± 0.0151 | +0.0121 |
| Annthyroid | iForest + Kurtosis (noisy) | 16 | 7200 | 512 | 0.7935 ± 0.0174 | -0.0183 |
| Annthyroid | iForest + Kurtosis (noisy) | 32 | 7200 | 512 | 0.7281 ± 0.0225 | -0.0838 |
| Annthyroid | iForest + Kurtosis (noisy) | 64 | 7200 | 512 | 0.6919 ± 0.0356 | -0.1199 |
| Annthyroid | iForest + Kurtosis (noisy) | 128 | 7200 | 512 | 0.5976 ± 0.0323 | -0.2142 |
| Annthyroid | iForest + Kurtosis (noisy) | 256 | 7200 | 512 | 0.5695 ± 0.0243 | -0.2424 |
| Annthyroid | iForest + Kurtosis (noisy) | 512 | 7200 | 512 | 0.5389 ± 0.0176 | -0.2729 |
| Annthyroid | kNN distance (noisy, ORCA substitute) | - | 7200 | 512 | 0.5256 | -0.2862 |

## Processing Time (seconds)

| Dataset | Method | Subspace (k) | Train + Selection (s) | Evaluation (s) | Total (s) |
|---|---|---:|---:|---:|---:|
| Mammography | iForest (clean original) | - | 0.1873 | 0.1222 | 0.3095 |
| Mammography | iForest + Kurtosis (noisy) | 2 | 1.2511 | 0.2098 | 1.4610 |
| Mammography | iForest + Kurtosis (noisy) | 4 | 1.2467 | 0.2064 | 1.4531 |
| Mammography | iForest + Kurtosis (noisy) | 6 | 1.2836 | 0.2366 | 1.5202 |
| Mammography | iForest + Kurtosis (noisy) | 8 | 1.3175 | 0.2626 | 1.5801 |
| Mammography | iForest + Kurtosis (noisy) | 16 | 1.3717 | 0.2888 | 1.6605 |
| Mammography | iForest + Kurtosis (noisy) | 32 | 1.3939 | 0.3004 | 1.6943 |
| Mammography | iForest + Kurtosis (noisy) | 64 | 1.4469 | 0.3137 | 1.7606 |
| Mammography | iForest + Kurtosis (noisy) | 128 | 1.6505 | 0.3140 | 1.9645 |
| Mammography | iForest + Kurtosis (noisy) | 256 | 1.7951 | 0.3318 | 2.1268 |
| Mammography | iForest + Kurtosis (noisy) | 512 | 2.0659 | 0.3336 | 2.3994 |
| Mammography | kNN distance (noisy, ORCA substitute) | - | 0.0039 | 2.5835 | 2.5874 |
| Annthyroid | iForest (clean original) | - | 0.2179 | 0.1055 | 0.3233 |
| Annthyroid | iForest + Kurtosis (noisy) | 2 | 1.1553 | 0.1723 | 1.3275 |
| Annthyroid | iForest + Kurtosis (noisy) | 4 | 1.1739 | 0.1744 | 1.3484 |
| Annthyroid | iForest + Kurtosis (noisy) | 6 | 1.1982 | 0.1893 | 1.3875 |
| Annthyroid | iForest + Kurtosis (noisy) | 8 | 1.2205 | 0.2013 | 1.4218 |
| Annthyroid | iForest + Kurtosis (noisy) | 16 | 1.3053 | 0.2277 | 1.5330 |
| Annthyroid | iForest + Kurtosis (noisy) | 32 | 1.3237 | 0.2163 | 1.5400 |
| Annthyroid | iForest + Kurtosis (noisy) | 64 | 1.3675 | 0.2317 | 1.5992 |
| Annthyroid | iForest + Kurtosis (noisy) | 128 | 1.5909 | 0.2425 | 1.8333 |
| Annthyroid | iForest + Kurtosis (noisy) | 256 | 1.6558 | 0.2361 | 1.8920 |
| Annthyroid | iForest + Kurtosis (noisy) | 512 | 1.8297 | 0.2483 | 2.0780 |
| Annthyroid | kNN distance (noisy, ORCA substitute) | - | 0.0026 | 1.2286 | 1.2312 |
