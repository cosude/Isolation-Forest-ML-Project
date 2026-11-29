"""
Tái lập Thí nghiệm 5.1 của bài báo: so sánh iForest với ORCA (thay bằng kNN), LOF và RF.

Kết quả trong data/results/:
* compare_methods_runs.csv: AUC và thời gian của từng lần chạy;
* compare_methods_summary.csv và .md: trung bình của từng phương pháp, đặt cạnh Bảng 3 của bài báo;
* compare_methods_config.json: tham số, phiên bản thư viện và cấu hình máy.

Cách chạy (từ thư mục gốc của repo)::
    python -m src.experiments.compare_methods
    python -m src.experiments.compare_methods --datasets pima breastw --runs 3
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest as SklearnIsolationForest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from src.algorithms import train_iforest
from src.experiments.common import (
    PAPER_DATASETS,
    RESULTS_DIR,
    benchmark_path,
    iforest_scores,
    load_benchmark,
    stratified_subsample,
)

METHODS = ["iforest", "sklearn_iforest", "knn", "lof", "rf"]
METHOD_LABELS = {
    "iforest": "iForest (this repository)",
    "sklearn_iforest": "iForest (scikit-learn)",
    "knn": "kNN distance (ORCA substitute)",
    "lof": "LOF",
    "rf": "RF proximity",
}
RANDOMIZED = {"iforest", "sklearn_iforest", "rf"}  # các phương pháp ngẫu nhiên, chạy lặp --runs lần
# phương pháp của nhóm -> cột tương ứng trong Bảng 3 của bài báo
PAPER_COLUMN = {"iforest": "iforest", "sklearn_iforest": "iforest", "knn": "orca", "lof": "lof", "rf": "rf"}

# AUC trong Bảng 3 của bài báo; None là ô NA
PAPER_AUC = {
    "http": {"iforest": 1.00, "orca": 0.36, "lof": None, "rf": None},
    "forestcover": {"iforest": 0.88, "orca": 0.83, "lof": None, "rf": None},
    "mulcross": {"iforest": 0.97, "orca": 0.33, "lof": None, "rf": None},
    "smtp": {"iforest": 0.88, "orca": 0.80, "lof": None, "rf": None},
    "shuttle": {"iforest": 1.00, "orca": 0.60, "lof": 0.55, "rf": None},
    "mammography": {"iforest": 0.86, "orca": 0.77, "lof": 0.67, "rf": None},
    "annthyroid": {"iforest": 0.82, "orca": 0.68, "lof": 0.72, "rf": None},
    "satellite": {"iforest": 0.71, "orca": 0.65, "lof": 0.52, "rf": None},
    "pima": {"iforest": 0.67, "orca": 0.71, "lof": 0.49, "rf": 0.65},
    "breastw": {"iforest": 0.99, "orca": 0.98, "lof": 0.37, "rf": 0.97},
    "arrhythmia": {"iforest": 0.80, "orca": 0.78, "lof": 0.73, "rf": 0.60},
    "ionosphere": {"iforest": 0.85, "orca": 0.92, "lof": 0.89, "rf": 0.85},
}
# Tổng thời gian (giây) trong Bảng 3 của bài báo
PAPER_TIME = {
    "http": {"iforest": 15.58, "orca": 9487.47, "lof": None, "rf": None},
    "forestcover": {"iforest": 16.33, "orca": 6995.17, "lof": None, "rf": None},
    "mulcross": {"iforest": 12.52, "orca": 2512.20, "lof": None, "rf": None},
    "smtp": {"iforest": 2.72, "orca": 267.45, "lof": None, "rf": None},
    "shuttle": {"iforest": 3.13, "orca": 156.66, "lof": 7489.74, "rf": None},
    "mammography": {"iforest": 0.66, "orca": 4.49, "lof": 14647.00, "rf": None},
    "annthyroid": {"iforest": 0.51, "orca": 2.32, "lof": 72.02, "rf": None},
    "satellite": {"iforest": 1.63, "orca": 8.51, "lof": 217.39, "rf": None},
    "pima": {"iforest": 0.28, "orca": 0.06, "lof": 1.14, "rf": 4.98},
    "breastw": {"iforest": 0.28, "orca": 0.04, "lof": 1.77, "rf": 3.10},
    "arrhythmia": {"iforest": 2.98, "orca": 0.49, "lof": 6.35, "rf": 2.32},
    "ionosphere": {"iforest": 0.48, "orca": 0.04, "lof": 0.64, "rf": 0.83},
}

RUN_FIELDS = ["dataset", "method", "run", "seed", "n", "d", "auc", "train_s", "eval_s", "total_s"]
SUMMARY_FIELDS = [
    "dataset", "method", "runs", "n", "d", "auc_mean", "auc_std", "paper_auc", "auc_diff",
    "auc_rel_diff_pct", "time_mean_s", "paper_time_s",
]


# Các hàm run_* cùng trả về (điểm số, thời gian huấn luyện, thời gian đánh giá),
# điểm số càng cao thì càng bất thường

# iForest của nhóm: dựng cây bằng train_iforest, chấm điểm bằng iforest_scores
def run_iforest(X, args, seed):
    start = time.perf_counter()
    forest = train_iforest(X, num_trees=args.trees, subsample_size=args.psi, random_seed=seed)
    trained = time.perf_counter()
    scores = iforest_scores(forest, X)
    return scores, trained - start, time.perf_counter() - trained


# iForest của scikit-learn, dùng để đối chiếu với code của nhóm
def run_sklearn_iforest(X, args, seed):
    model = SklearnIsolationForest(n_estimators=args.trees, max_samples=min(args.psi, X.shape[0]),
                                   random_state=seed, n_jobs=1)
    start = time.perf_counter()
    model.fit(X)
    trained = time.perf_counter()
    scores = -model.score_samples(X)  # scikit-learn cho điểm càng nhỏ càng bất thường nên đổi dấu
    return scores, trained - start, time.perf_counter() - trained


# Thay cho ORCA: khoảng cách trung bình tới k láng giềng gần nhất
def run_knn(X, args, seed):
    start = time.perf_counter()
    index = NearestNeighbors(n_neighbors=args.knn_k + 1, n_jobs=1).fit(X)  # +1 vì láng giềng gần nhất là chính nó
    trained = time.perf_counter()
    distances, _ = index.kneighbors(X)
    scores = distances[:, 1:].mean(axis=1)  # bỏ cột đầu (chính điểm đó)
    return scores, trained - start, time.perf_counter() - trained


# LOF với k láng giềng
def run_lof(X, args, seed):
    start = time.perf_counter()
    model = LocalOutlierFactor(n_neighbors=args.lof_k, n_jobs=1).fit(X)
    scores = -model.negative_outlier_factor_  # scikit-learn lưu giá trị âm nên đổi dấu
    return scores, None, time.perf_counter() - start


# RF không giám sát (Shi và Horvath, 2006): phân biệt dữ liệu thật với dữ liệu tổng hợp, rồi đo độ gần
def run_rf(X, args, seed):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    synthetic = rng.uniform(X.min(axis=0), X.max(axis=0), size=X.shape)  # n điểm rải đều trong [min, max]
    data = np.vstack([X, synthetic])
    labels = np.concatenate([np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)])
    forest = RandomForestClassifier(n_estimators=args.trees, random_state=seed, n_jobs=1).fit(data, labels)
    leaves = forest.apply(X)  # lá mà từng điểm thật rơi vào ở mỗi cây
    # độ gần prox(i, j): tỉ lệ số cây mà i và j rơi vào cùng một lá
    proximity = np.zeros((n, n))
    for t in range(leaves.shape[1]):
        column = leaves[:, t]
        proximity += column[:, None] == column[None, :]
    proximity /= leaves.shape[1]
    np.fill_diagonal(proximity, 0.0)
    scores = n / np.maximum((proximity ** 2).sum(axis=1), 1e-12)  # ít gần với mọi điểm thì điểm cao
    return scores, None, time.perf_counter() - start


RUNNERS = {
    "iforest": run_iforest,
    "sklearn_iforest": run_sklearn_iforest,
    "knn": run_knn,
    "lof": run_lof,
    "rf": run_rf,
}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# Gộp các lần chạy theo (bộ dữ liệu, phương pháp) và tính chênh lệch so với bài báo
def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    keys = sorted({(r["dataset"], r["method"]) for r in rows},
                  key=lambda k: (list(PAPER_DATASETS).index(k[0]), METHODS.index(k[1])))
    for dataset, method in keys:
        group = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
        aucs = np.array([r["auc"] for r in group], dtype=float)
        times = np.array([r["total_s"] for r in group], dtype=float)
        column = PAPER_COLUMN[method]
        paper_auc = PAPER_AUC[dataset][column]
        auc_mean = float(aucs.mean())
        summary.append({
            "dataset": dataset,
            "method": method,
            "runs": len(group),
            "n": group[0]["n"],
            "d": group[0]["d"],
            "auc_mean": round(auc_mean, 4),
            "auc_std": round(float(aucs.std(ddof=1)), 4) if len(group) > 1 else 0.0,
            "paper_auc": paper_auc,
            "auc_diff": None if paper_auc is None else round(auc_mean - paper_auc, 4),  # nhóm trừ bài báo
            "auc_rel_diff_pct": None if paper_auc is None else round(100 * (auc_mean - paper_auc) / paper_auc, 2),
            "time_mean_s": round(float(times.mean()), 4),
            "paper_time_s": PAPER_TIME[dataset][column],
        })
    return summary


def _fmt(value, digits=2):
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


# Ghi hai bảng Markdown (AUC và thời gian) để đưa vào báo cáo
def write_markdown(path: Path, summary: list[dict], config: dict) -> None:
    lines = [
        "# Experiment 5.1: comparison with ORCA, LOF and RF",
        "",
        f"Generated on {config['started_at']} with {config['runs']} run(s) for randomized methods"
        + (f", stratified sub-sample of at most {config['max_samples']} instances per dataset."
           if config["max_samples"] else "."),
        "",
        "## AUC",
        "",
        "| Dataset | Method | n | AUC (ours) | AUC (paper) | Difference | Relative difference |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        auc = _fmt(row["auc_mean"], 3)
        if row["runs"] > 1:
            auc += f" ± {row['auc_std']:.3f}"
        rel = "NA" if row["auc_rel_diff_pct"] is None else f"{row['auc_rel_diff_pct']:+.1f}%"
        diff = "NA" if row["auc_diff"] is None else f"{row['auc_diff']:+.3f}"
        lines.append(f"| {PAPER_DATASETS[row['dataset']]['name']} | {METHOD_LABELS[row['method']]} | "
                     f"{row['n']} | {auc} | {_fmt(row['paper_auc'])} | {diff} | {rel} |")
    lines += [
        "",
        "## Processing time (seconds)",
        "",
        "| Dataset | Method | Time (ours) | Time (paper) | Ratio to iForest (ours) | Ratio to iForest (paper) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    # so thời gian theo tỉ lệ với iForest, vì máy năm 2008 khác máy hiện nay
    base = {r["dataset"]: r for r in summary if r["method"] == "iforest"}
    for row in summary:
        ref = base.get(row["dataset"])
        ours_ratio = row["time_mean_s"] / ref["time_mean_s"] if ref and ref["time_mean_s"] > 0 else None
        paper_ref = PAPER_TIME[row["dataset"]]["iforest"]
        paper_ratio = None if row["paper_time_s"] is None else row["paper_time_s"] / paper_ref
        lines.append(f"| {PAPER_DATASETS[row['dataset']]['name']} | {METHOD_LABELS[row['method']]} | "
                     f"{_fmt(row['time_mean_s'], 3)} | {_fmt(row['paper_time_s'])} | "
                     f"{_fmt(ours_ratio)} | {_fmt(paper_ratio)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Experiment 5.1 of Liu et al. (2008).")
    parser.add_argument("--datasets", nargs="+", choices=list(PAPER_DATASETS), default=list(PAPER_DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--runs", type=int, default=10, help="repetitions of randomized methods (default 10)")
    parser.add_argument("--seed", type=int, default=42, help="seed of the first run (default 42)")
    parser.add_argument("--trees", type=int, default=100, help="number of trees t (default 100)")
    parser.add_argument("--psi", type=int, default=256, help="sub-sampling size psi (default 256)")
    parser.add_argument("--knn-k", type=int, default=5, help="neighbors of the kNN score (default 5)")
    parser.add_argument("--lof-k", type=int, default=10, help="neighbors of LOF (default 10)")
    parser.add_argument("--rf-max-n", type=int, default=1000, help="largest n on which RF is run (default 1000)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="stratified sub-sample of each dataset, for quick runs (default: full data)")
    parser.add_argument("--output-prefix", default="compare_methods", help="prefix of the output files")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = RESULTS_DIR / args.output_prefix
    # cấu hình của lần chạy, dùng cho mục "Datasets and environment configuration"
    config = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        **{key: value for key, value in vars(args).items()},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "datasets_used": {},
    }

    rows: list[dict] = []
    for dataset in args.datasets:
        if not benchmark_path(dataset).exists():
            print(f"[skip] {dataset}: not downloaded")
            continue
        X, y = load_benchmark(dataset)
        if args.max_samples:  # chỉ dùng khi chạy thử nhanh
            X, y = stratified_subsample(X, y, args.max_samples, np.random.default_rng(args.seed))
        n, d = X.shape
        config["datasets_used"][dataset] = {"n": n, "d": d, "anomalies": int(y.sum())}
        print(f"\n=== {PAPER_DATASETS[dataset]['name']} (n={n}, d={d}, anomalies={int(y.sum())})")

        for method in args.methods:
            if method == "rf" and n > args.rf_max_n:  # ma trận độ gần n x n quá lớn
                print(f"  {METHOD_LABELS[method]:<32} skipped (n > {args.rf_max_n})")
                continue
            runs = args.runs if method in RANDOMIZED else 1
            aucs, totals = [], []
            for run in range(runs):
                seed = args.seed + run
                scores, train_s, eval_s = RUNNERS[method](X, args, seed)
                auc = float(roc_auc_score(y, scores))  # nhãn y chỉ dùng ở đây, sau khi đã chấm điểm
                total_s = eval_s + (train_s or 0.0)
                rows.append({
                    "dataset": dataset, "method": method, "run": run, "seed": seed if method in RANDOMIZED else "",
                    "n": n, "d": d, "auc": round(auc, 6),
                    "train_s": "" if train_s is None else round(train_s, 6),
                    "eval_s": "" if train_s is None else round(eval_s, 6),
                    "total_s": round(total_s, 6),
                })
                aucs.append(auc)
                totals.append(total_s)
            spread = f" +/- {np.std(aucs, ddof=1):.3f}" if runs > 1 else ""
            print(f"  {METHOD_LABELS[method]:<32} AUC {np.mean(aucs):.3f}{spread}   time {np.mean(totals):.3f} s")

        write_csv(Path(f"{prefix}_runs.csv"), RUN_FIELDS, rows)  # ghi sau mỗi bộ để không mất kết quả nếu bị ngắt

    summary = summarize(rows)
    config["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_csv(Path(f"{prefix}_summary.csv"), SUMMARY_FIELDS, summary)
    write_markdown(Path(f"{prefix}_summary.md"), summary, config)
    Path(f"{prefix}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
