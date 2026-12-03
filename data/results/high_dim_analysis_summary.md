# Experiment 5.3: High-Dimensional Data Analysis (Kurtosis Subspace Selection)

Generated on 2026-12-03T21:34:14 with 10 run(s) for randomized methods, `t=100`, `psi=256`, `d_noise=506` (noise seed `12345`), `knn_k=5`.

## Key Findings

- **Mammography**: clean iForest AUC = 0.8598 (0.235 s); peak Kurtosis iForest at k=2: AUC = 0.8457 (0.686 s); unreduced k=512: AUC = 0.5360 (1.154 s); noisy kNN AUC = 0.7948 (0.641 s).
- **Annthyroid**: clean iForest AUC = 0.8118 (0.212 s); peak Kurtosis iForest at k=2: AUC = 0.9617 (0.647 s); unreduced k=512: AUC = 0.5389 (1.115 s); noisy kNN AUC = 0.5256 (0.354 s).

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
| Mammography | iForest (clean original) | - | 0.1339 | 0.1013 | 0.2352 |
| Mammography | iForest + Kurtosis (noisy) | 2 | 0.5363 | 0.1496 | 0.6858 |
| Mammography | iForest + Kurtosis (noisy) | 4 | 0.5088 | 0.1428 | 0.6516 |
| Mammography | iForest + Kurtosis (noisy) | 6 | 0.5448 | 0.1637 | 0.7085 |
| Mammography | iForest + Kurtosis (noisy) | 8 | 0.5668 | 0.1776 | 0.7444 |
| Mammography | iForest + Kurtosis (noisy) | 16 | 0.6355 | 0.2074 | 0.8429 |
| Mammography | iForest + Kurtosis (noisy) | 32 | 0.6922 | 0.2429 | 0.9352 |
| Mammography | iForest + Kurtosis (noisy) | 64 | 0.7943 | 0.2866 | 1.0809 |
| Mammography | iForest + Kurtosis (noisy) | 128 | 0.7605 | 0.2538 | 1.0143 |
| Mammography | iForest + Kurtosis (noisy) | 256 | 0.7651 | 0.2370 | 1.0021 |
| Mammography | iForest + Kurtosis (noisy) | 512 | 0.9228 | 0.2314 | 1.1542 |
| Mammography | kNN distance (noisy, ORCA substitute) | - | 0.0052 | 0.6362 | 0.6414 |
| Annthyroid | iForest (clean original) | - | 0.1316 | 0.0808 | 0.2124 |
| Annthyroid | iForest + Kurtosis (noisy) | 2 | 0.5387 | 0.1086 | 0.6472 |
| Annthyroid | iForest + Kurtosis (noisy) | 4 | 0.6268 | 0.1229 | 0.7497 |
| Annthyroid | iForest + Kurtosis (noisy) | 6 | 0.6680 | 0.1312 | 0.7991 |
| Annthyroid | iForest + Kurtosis (noisy) | 8 | 0.5649 | 0.1194 | 0.6843 |
| Annthyroid | iForest + Kurtosis (noisy) | 16 | 0.6015 | 0.1416 | 0.7431 |
| Annthyroid | iForest + Kurtosis (noisy) | 32 | 0.6554 | 0.1583 | 0.8137 |
| Annthyroid | iForest + Kurtosis (noisy) | 64 | 0.6624 | 0.1635 | 0.8259 |
| Annthyroid | iForest + Kurtosis (noisy) | 128 | 0.7058 | 0.1715 | 0.8773 |
| Annthyroid | iForest + Kurtosis (noisy) | 256 | 0.7459 | 0.1728 | 0.9187 |
| Annthyroid | iForest + Kurtosis (noisy) | 512 | 0.9304 | 0.1843 | 1.1146 |
| Annthyroid | kNN distance (noisy, ORCA substitute) | - | 0.0035 | 0.3508 | 0.3543 |
