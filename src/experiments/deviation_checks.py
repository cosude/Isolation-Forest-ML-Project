"""
Kết quả của script:
* data/results/deviation_checks.md: các phép kiểm tra dùng để giải thích chỗ lệch giữa kết quả
  của nhóm và bài báo (mục Results and comparative analysis của báo cáo).

Cách chạy (từ thư mục gốc của repo)::
    python -m src.experiments.deviation_checks
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from src.experiments.common import PAPER_DATASETS, RESULTS_DIR, load_benchmark
from src.experiments.compare_methods import PAPER_AUC
from src.experiments.high_dim_analysis import augment_with_noise, compute_kurtosis


# Điểm kNN như trong compare_methods: khoảng cách trung bình tới k láng giềng gần nhất
def knn_scores(X: np.ndarray, k: int = 5) -> np.ndarray:
    distances, _ = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(X).kneighbors(X)
    return distances[:, 1:].mean(axis=1)


# Chuẩn hóa z-score: mỗi thuộc tính về trung bình 0, độ lệch chuẩn 1
def zscore(X: np.ndarray) -> np.ndarray:
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - X.mean(axis=0)) / std


# Chuẩn hóa min-max: mỗi thuộc tính về khoảng [0, 1]
def minmax(X: np.ndarray) -> np.ndarray:
    span = X.max(axis=0) - X.min(axis=0)
    span[span == 0] = 1.0
    return (X - X.min(axis=0)) / span


# AUC của kNN trên dữ liệu thô và dữ liệu đã chuẩn hóa, đặt cạnh AUC của ORCA trong bài báo
def knn_scaling_section(datasets: list[str]) -> list[str]:
    lines = [
        "## kNN AUC under attribute scaling (Experiment 5.1)",
        "",
        "| Dataset | Raw | z-score | Min-max | ORCA (paper) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in datasets:
        X, y = load_benchmark(key)
        aucs = [roc_auc_score(y, knn_scores(transform(X))) for transform in (lambda a: a, zscore, minmax)]
        lines.append(f"| {PAPER_DATASETS[key]['name']} | {aucs[0]:.3f} | {aucs[1]:.3f} | {aucs[2]:.3f} | "
                     f"{PAPER_AUC[key]['orca']:.2f} |")
        print(f"  kNN scaling: {key} done")
    return lines


# Độ nhọn, AUC khi xếp hạng bằng một thuộc tính, và số lần thuộc tính lọt vào top-2 theo độ nhọn (Thí nghiệm 5.3)
def attribute_section(key: str, subsamples: int, psi: int, seed: int) -> list[str]:
    X, y = load_benchmark(key)
    d = X.shape[1]
    kurtosis = compute_kurtosis(X)
    # AUC theo chiều tốt hơn, vì một thuộc tính có thể bất thường ở phía giá trị nhỏ
    single_auc = [max(roc_auc_score(y, X[:, j]), roc_auc_score(y, -X[:, j])) for j in range(d)]
    noisy = augment_with_noise(X, n_noise=506, noise_seed=12345)  # cùng nhiễu với high_dim_analysis
    rng = np.random.default_rng(seed)
    top2: Counter = Counter()
    noise_max = []
    for _ in range(subsamples):
        sub_kurtosis = compute_kurtosis(noisy[rng.choice(noisy.shape[0], psi, replace=False)])
        top2.update(np.argsort(-sub_kurtosis)[:2].tolist())
        noise_max.append(sub_kurtosis[d:].max())
    lines = [
        f"## {PAPER_DATASETS[key]['name']}: original attributes (Experiment 5.3)",
        "",
        f"| Attribute | Std | Excess kurtosis | Single-attribute AUC | In top-2 (of {subsamples} sub-samples) |",
        "|---:|---:|---:|---:|---:|",
    ]
    std = X.std(axis=0)  # so với độ lệch chuẩn 0.29 của nhiễu đều trên [0, 1]
    for j in range(d):
        lines.append(f"| {j + 1} | {std[j]:.3f} | {kurtosis[j]:.2f} | {single_auc[j]:.3f} | {top2[j]} |")
    lines += ["", f"Highest excess kurtosis among the 506 noise attributes in a sub-sample of {psi}: "
                  f"mean {np.mean(noise_max):.2f}, maximum {np.max(noise_max):.2f}."]
    return lines


# Số hàng trùng lặp của một bộ dữ liệu (LOF nhạy với các điểm trùng nhau)
def duplicate_section(key: str) -> list[str]:
    X, _ = load_benchmark(key)
    _, counts = np.unique(X, axis=0, return_counts=True)
    return [f"## Duplicates in {PAPER_DATASETS[key]['name']}", "",
            f"{X.shape[0]} rows, {counts.size} distinct rows, {int(counts[counts > 1].sum())} rows belong to "
            f"groups of identical rows; values range from {X.min():g} to {X.max():g}."]


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostics used to explain deviations from the paper.")
    parser.add_argument("--datasets", nargs="+", choices=list(PAPER_DATASETS), default=list(PAPER_DATASETS))
    parser.add_argument("--subsamples", type=int, default=100, help="sub-samples for the kurtosis ranking")
    parser.add_argument("--psi", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    lines = ["# Deviation checks", ""]
    lines += knn_scaling_section(args.datasets) + [""]
    for key in ("mammography", "annthyroid"):
        lines += attribute_section(key, args.subsamples, args.psi, args.seed) + [""]
    lines += duplicate_section("breastw")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "deviation_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Results written to {RESULTS_DIR / 'deviation_checks.md'}")


if __name__ == "__main__":
    main()
