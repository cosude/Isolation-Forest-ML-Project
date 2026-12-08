"""
Kết quả của script (hai phép thử bổ sung của Thí nghiệm 5.1 trong bài báo):
* data/results/compare_methods_extra.md: AUC của iForest theo số cây t (Hình 5 của bài báo) và
  AUC của kNN với k = 5 và k = 150 trên Http, Mulcross (bài báo chạy ORCA với k = 150);
* data/results/compare_methods_extra_trees.csv: AUC theo từng giá trị t từ 1 đến 100;
* data/results/compare_methods_extra_config.json: tham số, phiên bản thư viện và cấu hình máy.

Cách chạy (từ thư mục gốc của repo)::
    python -m src.experiments.compare_methods_extra
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from datetime import datetime

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from src.algorithms import train_iforest
from src.experiments.common import PAPER_DATASETS, RESULTS_DIR, _accumulate_path_lengths, load_benchmark
from src.experiments.compare_methods import PAPER_AUC

REPORTED_TREES = [1, 2, 5, 10, 20, 50, 100]


# Độ dài đường đi của mọi điểm trên một cây
def tree_path_lengths(tree, X: np.ndarray) -> np.ndarray:
    out = np.zeros(X.shape[0])
    _accumulate_path_lengths(tree.root, X, np.arange(X.shape[0]), 0, out)
    return out


# AUC khi chỉ dùng t cây đầu tiên của một rừng, với mọi t từ 1 đến số cây của rừng
def auc_by_trees(X: np.ndarray, y: np.ndarray, trees: int, psi: int, seed: int) -> np.ndarray:
    forest = train_iforest(X, num_trees=trees, subsample_size=psi, random_seed=seed)
    paths = np.stack([tree_path_lengths(tree, X) for tree in forest.trees])
    mean_paths = np.cumsum(paths, axis=0) / np.arange(1, trees + 1)[:, None]  # E(h(x)) sau t cây
    # s giảm dần theo E(h(x)), nên xếp theo -E(h(x)) cho cùng AUC với điểm s
    return np.array([roc_auc_score(y, -mean_paths[t]) for t in range(trees)])


# Điểm kNN như trong compare_methods, truy vấn theo từng khối để k lớn không làm tràn bộ nhớ
def knn_scores_chunked(X: np.ndarray, k: int, chunk: int = 20000) -> np.ndarray:
    index = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(X)
    scores = np.empty(X.shape[0])
    for start in range(0, X.shape[0], chunk):
        distances, _ = index.kneighbors(X[start:start + chunk])
        scores[start:start + chunk] = distances[:, 1:].mean(axis=1)
    return scores


# t nhỏ nhất mà từ đó trở đi AUC trung bình luôn cách giá trị ở t lớn nhất không quá tol
def stable_from(mean_auc: np.ndarray, tol: float) -> int:
    within = np.abs(mean_auc - mean_auc[-1]) <= tol
    t = len(mean_auc)
    while t > 1 and within[t - 2]:
        t -= 1
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description="Extra checks of Experiment 5.1: number of trees and k = 150.")
    parser.add_argument("--tree-datasets", nargs="+", choices=list(PAPER_DATASETS), default=["arrhythmia", "satellite"])
    parser.add_argument("--knn-datasets", nargs="+", choices=list(PAPER_DATASETS), default=["http", "mulcross"])
    parser.add_argument("--knn-k", nargs="+", type=int, default=[5, 150])
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--psi", type=int, default=256)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now().isoformat(timespec="seconds")
    lines = [
        "# Experiment 5.1: extra checks", "",
        f"Generated on {started}; iForest with psi = {args.psi}, {args.runs} runs (seeds {args.seed} to "
        f"{args.seed + args.runs - 1}).", "",
        "## AUC of iForest by number of trees t (Figure 5 of the paper)", "",
        "| Dataset | " + " | ".join(f"t = {t}" for t in REPORTED_TREES) + f" | Within {args.tolerance} of t = {args.trees} from |",
        "|---|" + "---:|" * (len(REPORTED_TREES) + 1),
    ]
    curve_rows = []
    for key in args.tree_datasets:
        X, y = load_benchmark(key)
        aucs = np.stack([auc_by_trees(X, y, args.trees, args.psi, args.seed + r) for r in range(args.runs)])
        mean, std = aucs.mean(axis=0), aucs.std(axis=0, ddof=1)
        cells = [f"{mean[t - 1]:.3f} ± {std[t - 1]:.3f}" for t in REPORTED_TREES if t <= args.trees]
        lines.append(f"| {PAPER_DATASETS[key]['name']} | " + " | ".join(cells) +
                     f" | t = {stable_from(mean, args.tolerance)} |")
        curve_rows += [{"dataset": key, "t": t + 1, "auc_mean": round(float(mean[t]), 6),
                        "auc_std": round(float(std[t]), 6)} for t in range(args.trees)]
        print(f"  trees: {key} done")

    lines += ["", "## kNN with a larger neighbourhood (paper: ORCA with k = 150)", "",
              "| Dataset | k | AUC | Time (s) | ORCA k = 5 (paper) |", "|---|---:|---:|---:|---:|"]
    for key in args.knn_datasets:
        X, y = load_benchmark(key)
        for k in args.knn_k:
            start = time.perf_counter()
            auc = roc_auc_score(y, knn_scores_chunked(X, k))
            elapsed = time.perf_counter() - start
            lines.append(f"| {PAPER_DATASETS[key]['name']} | {k} | {auc:.3f} | {elapsed:.1f} | "
                         f"{PAPER_AUC[key]['orca']:.2f} |")
            print(f"  kNN: {key} k={k} AUC {auc:.3f} ({elapsed:.1f} s)")

    with (RESULTS_DIR / "compare_methods_extra_trees.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "t", "auc_mean", "auc_std"])
        writer.writeheader()
        writer.writerows(curve_rows)
    (RESULTS_DIR / "compare_methods_extra.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = {
        "started_at": started,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        **vars(args),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    (RESULTS_DIR / "compare_methods_extra_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Results written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
