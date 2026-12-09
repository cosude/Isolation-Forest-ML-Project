"""
Thí nghiệm bonus: so sánh Extended Isolation Forest (EIF) với iForest gốc.

Gắn với Limitation 1 và Improvement 1a ở mục 1.7 của báo cáo: cách cắt song song trục
của iForest tạo ra "ghost cluster" và khó cô lập điểm bất thường bị dữ liệu bao quanh.

Ba phương pháp, cùng t = 100 cây và psi = 256:
* iforest: iForest của nhóm (src/algorithms/iforest.py);
* eif_0: EIF với mức mở rộng 0, tức cắt song song trục; dùng để kiểm tra EIF cài đúng
  (phải cho kết quả tương đương iforest);
* eif_full: EIF với mức mở rộng d - 1, siêu phẳng có hướng tự do;
* eif_full_unscaled: như eif_full nhưng chạy trên dữ liệu chưa chuẩn hóa (chỉ ở phần benchmark),
  để thấy EIF phụ thuộc thang đo của các thuộc tính còn iForest thì không.

Các bộ benchmark được chuẩn hóa z-score từng thuộc tính trước khi chạy (--scaling); việc này
không làm thay đổi iForest nhưng cần cho EIF.

Hai phần:
1. Dữ liệu 2 chiều tự sinh (two_blobs, ring trong synthetic_data.py): AUC-ROC, AUC-PR và
   bản đồ điểm bất thường trên lưới (eif_scoremap_<tên>.png).
2. Các bộ benchmark đã tải về (mặc định cả 12 bộ của bài báo): AUC-ROC, AUC-PR và thời gian.

Kết quả trong data/results/:
* eif_comparison_runs.csv: từng lần chạy;
* eif_comparison_summary.csv và .md: trung bình theo (bộ dữ liệu, phương pháp) và chênh lệch EIF - iForest;
* eif_scoremap_two_blobs.png, eif_scoremap_ring.png;
* eif_comparison_config.json: tham số, phiên bản thư viện và cấu hình máy.

Cách chạy (từ thư mục gốc của repo)::
    python -m src.experiments.download_datasets
    python -m src.experiments.eif_comparison
    python -m src.experiments.eif_comparison --datasets ionosphere satellite --runs 3
    python -m src.experiments.eif_comparison --no-benchmarks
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
from sklearn.metrics import average_precision_score, roc_auc_score

from src.algorithms import evaluate_eif, train_eif, train_iforest
from src.experiments.common import (
    PAPER_DATASETS,
    RESULTS_DIR,
    benchmark_path,
    iforest_scores,
    load_benchmark,
    stratified_subsample,
)
from src.experiments.synthetic_data import SYNTHETIC_DATASETS

METHODS = ["iforest", "eif_0", "eif_full", "eif_full_unscaled"]
METHOD_LABELS = {
    "iforest": "iForest (axis-parallel)",
    "eif_0": "EIF, extension level 0",
    "eif_full": "EIF, full extension (d - 1)",
    "eif_full_unscaled": "EIF, full extension, unscaled",
}
# eif_full_unscaled chạy trên dữ liệu gốc (không chuẩn hóa), chỉ áp dụng cho benchmark
UNSCALED_METHODS = {"eif_full_unscaled"}
SYNTHETIC_LABELS = {"two_blobs": "Two blobs (synthetic)", "ring": "Ring (synthetic)"}

RUN_FIELDS = ["dataset", "kind", "method", "extension_level", "run", "seed", "n", "d",
              "auc_roc", "auc_pr", "train_s", "eval_s", "total_s"]
SUMMARY_FIELDS = ["dataset", "kind", "method", "extension_level", "runs", "n", "d",
                  "auc_roc_mean", "auc_roc_std", "auc_pr_mean", "auc_pr_std",
                  "auc_roc_diff_vs_iforest", "auc_pr_diff_vs_iforest", "total_mean_s"]


def extension_level(method: str, d: int) -> int:
    return 0 if method in {"iforest", "eif_0"} else d - 1


# Chuẩn hóa từng thuộc tính. iForest không đổi khi đổi thang đo một thuộc tính (ngưỡng lấy đều
# trong [min, max]), nhưng EIF thì có: siêu phẳng với n ~ N(0, I) bị thuộc tính có thang đo lớn
# chi phối. Không dùng nhãn nên vẫn là học không giám sát.
def scale_features(X: np.ndarray, scaling: str) -> np.ndarray:
    if scaling == "none":
        return X
    if scaling == "minmax":
        span = X.max(axis=0) - X.min(axis=0)
        return (X - X.min(axis=0)) / np.where(span > 0, span, 1.0)
    std = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(std > 0, std, 1.0)  # zscore


# Trả về (điểm số, thời gian huấn luyện, thời gian chấm điểm); điểm càng cao càng bất thường
def run_method(method: str, X: np.ndarray, trees: int, psi: int, seed: int):
    start = time.perf_counter()
    if method == "iforest":
        forest = train_iforest(X, num_trees=trees, subsample_size=psi, random_seed=seed)
    else:
        forest = train_eif(X, num_trees=trees, subsample_size=psi,
                           extension_level=extension_level(method, X.shape[1]), random_seed=seed)
    trained = time.perf_counter()
    scores = iforest_scores(forest, X) if method == "iforest" else evaluate_eif(forest, X)
    return scores, trained - start, time.perf_counter() - trained


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _dataset_order(key: str) -> int:
    order = list(SYNTHETIC_DATASETS) + list(PAPER_DATASETS)
    return order.index(key) if key in order else len(order)


# Gộp các lần chạy theo (bộ dữ liệu, phương pháp) và tính chênh lệch so với iForest
def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    keys = sorted({(r["dataset"], r["method"]) for r in rows},
                  key=lambda k: (_dataset_order(k[0]), METHODS.index(k[1])))
    for dataset, method in keys:
        group = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
        roc = np.array([r["auc_roc"] for r in group], dtype=float)
        pr = np.array([r["auc_pr"] for r in group], dtype=float)
        summary.append({
            "dataset": dataset, "kind": group[0]["kind"], "method": method,
            "extension_level": group[0]["extension_level"], "runs": len(group),
            "n": group[0]["n"], "d": group[0]["d"],
            "auc_roc_mean": round(float(roc.mean()), 4),
            "auc_roc_std": round(float(roc.std(ddof=1)), 4) if len(group) > 1 else 0.0,
            "auc_pr_mean": round(float(pr.mean()), 4),
            "auc_pr_std": round(float(pr.std(ddof=1)), 4) if len(group) > 1 else 0.0,
            "auc_roc_diff_vs_iforest": None, "auc_pr_diff_vs_iforest": None,
            "total_mean_s": round(float(np.mean([r["total_s"] for r in group])), 4),
        })
    base = {r["dataset"]: r for r in summary if r["method"] == "iforest"}
    for row in summary:
        ref = base.get(row["dataset"])
        if ref is not None and row["method"] != "iforest":
            row["auc_roc_diff_vs_iforest"] = round(row["auc_roc_mean"] - ref["auc_roc_mean"], 4)
            row["auc_pr_diff_vs_iforest"] = round(row["auc_pr_mean"] - ref["auc_pr_mean"], 4)
    return summary


def _name(dataset: str) -> str:
    if dataset in SYNTHETIC_LABELS:
        return SYNTHETIC_LABELS[dataset]
    return PAPER_DATASETS[dataset]["name"]


def _signed(value) -> str:
    return "" if value is None else f" ({value:+.3f})"


# Bảng Markdown: mỗi bộ dữ liệu một dòng, mỗi phương pháp một cột
def write_markdown(path: Path, summary: list[dict], config: dict) -> None:
    lines = [
        "# Bonus experiment: Extended Isolation Forest vs. iForest",
        "",
        f"Generated on {config['started_at']} with t = {config['trees']}, psi = {config['psi']} and "
        f"{config['runs']} run(s) per method (seeds {config['seed']} to {config['seed'] + config['runs'] - 1})"
        + (f", stratified sub-sample of at most {config['max_samples']} instances per benchmark."
           if config["max_samples"] else "."),
        f"Benchmarks are scaled per attribute with `{config['scaling']}` before every method, except "
        "\"unscaled\", which runs on the raw attributes. Synthetic data are not scaled.",
        "Values are mean ± standard deviation; the number in brackets is the difference to iForest.",
    ]
    by_dataset: dict[str, dict[str, dict]] = {}
    for row in summary:
        by_dataset.setdefault(row["dataset"], {})[row["method"]] = row
    methods = [m for m in METHODS if any(m in v for v in by_dataset.values())]
    for metric, title in [("auc_roc", "AUC-ROC"), ("auc_pr", "AUC-PR (average precision)")]:
        lines += ["", f"## {title}", "",
                  "| Dataset | n | d | " + " | ".join(METHOD_LABELS[m] for m in methods) + " |",
                  "|---|---:|---:|" + "---:|" * len(methods)]
        for dataset, rows in by_dataset.items():
            first = next(iter(rows.values()))
            cells = []
            for m in methods:
                r = rows.get(m)
                cells.append("NA" if r is None else
                             f"{r[metric + '_mean']:.3f} ± {r[metric + '_std']:.3f}"
                             + _signed(r[metric + "_diff_vs_iforest"]))
            lines.append(f"| {_name(dataset)} | {first['n']} | {first['d']} | " + " | ".join(cells) + " |")
    lines += ["", "## Processing time (seconds, training + scoring)", "",
              "| Dataset | " + " | ".join(METHOD_LABELS[m] for m in methods) + " | Ratio EIF full / iForest |",
              "|---|" + "---:|" * (len(methods) + 1)]
    for dataset, rows in by_dataset.items():
        cells = ["NA" if m not in rows else f"{rows[m]['total_mean_s']:.3f}" for m in methods]
        ratio = (rows["eif_full"]["total_mean_s"] / rows["iforest"]["total_mean_s"]
                 if "eif_full" in rows and "iforest" in rows and rows["iforest"]["total_mean_s"] > 0 else None)
        lines.append(f"| {_name(dataset)} | " + " | ".join(cells) + f" | {'NA' if ratio is None else f'{ratio:.2f}'} |")
    wins = [rows for rows in by_dataset.values() if "eif_full" in rows and "iforest" in rows]
    if wins:
        better = sum(r["eif_full"]["auc_roc_mean"] > r["iforest"]["auc_roc_mean"] for r in wins)
        lines += ["", f"EIF (full extension) has a higher mean AUC-ROC than iForest on {better} of {len(wins)} datasets."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Bản đồ điểm bất thường trên lưới cho iForest và EIF đầy đủ, cùng dữ liệu và cùng seed
def plot_score_maps(path: Path, name: str, X: np.ndarray, y: np.ndarray,
                    trees: int, psi: int, seed: int, resolution: int = 200) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    margin = 2.0
    lo = X.min(axis=0) - margin
    hi = X.max(axis=0) + margin
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], resolution), np.linspace(lo[1], hi[1], resolution))
    grid = np.column_stack([gx.ravel(), gy.ravel()])

    panels = [
        ("iForest (axis-parallel cuts)",
         iforest_scores(train_iforest(X, num_trees=trees, subsample_size=psi, random_seed=seed), grid)),
        ("EIF (full extension)",
         evaluate_eif(train_eif(X, num_trees=trees, subsample_size=psi, extension_level=None,
                                random_seed=seed), grid)),
    ]
    vmin = min(s.min() for _, s in panels)
    vmax = max(s.max() for _, s in panels)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, (title, scores) in zip(axes, panels):
        image = ax.contourf(gx, gy, scores.reshape(gx.shape), levels=30, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.scatter(*X[y == 0].T, s=3, c="white", alpha=0.5, linewidths=0, label="normal")
        ax.scatter(*X[y == 1].T, s=12, c="red", marker="x", linewidths=0.8, label="anomaly")
        ax.set_title(title)
        ax.set_aspect("equal")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.colorbar(image, ax=axes, shrink=0.85, label="Anomaly score s(x)")
    fig.suptitle(f"{SYNTHETIC_LABELS.get(name, name)}: anomaly score maps (t = {trees}, psi = {psi})")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_dataset(dataset: str, kind: str, X: np.ndarray, y: np.ndarray, args, rows: list[dict],
                X_unscaled: np.ndarray | None = None) -> None:
    n, d = X.shape
    print(f"\n=== {_name(dataset)} (n={n}, d={d}, anomalies={int(y.sum())})")
    for method in args.methods:
        if method in UNSCALED_METHODS and X_unscaled is None:
            continue  # chỉ có ý nghĩa khi dữ liệu đã được chuẩn hóa
        data = X_unscaled if method in UNSCALED_METHODS else X
        level = extension_level(method, d)
        rocs, prs, totals = [], [], []
        for run in range(args.runs):
            seed = args.seed + run
            scores, train_s, eval_s = run_method(method, data, args.trees, args.psi, seed)
            roc = float(roc_auc_score(y, scores))  # nhãn y chỉ dùng ở đây, sau khi đã chấm điểm
            pr = float(average_precision_score(y, scores))
            rows.append({
                "dataset": dataset, "kind": kind, "method": method, "extension_level": level,
                "run": run, "seed": seed, "n": n, "d": d,
                "auc_roc": round(roc, 6), "auc_pr": round(pr, 6),
                "train_s": round(train_s, 6), "eval_s": round(eval_s, 6), "total_s": round(train_s + eval_s, 6),
            })
            rocs.append(roc)
            prs.append(pr)
            totals.append(train_s + eval_s)
        spread = f" +/- {np.std(rocs, ddof=1):.3f}" if args.runs > 1 else ""
        print(f"  {METHOD_LABELS[method]:<30} AUC-ROC {np.mean(rocs):.3f}{spread}   "
              f"AUC-PR {np.mean(prs):.3f}   time {np.mean(totals):.3f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Extended Isolation Forest with iForest.")
    parser.add_argument("--datasets", nargs="+", choices=list(PAPER_DATASETS), default=list(PAPER_DATASETS),
                        help="benchmark datasets (default: all twelve of the paper)")
    parser.add_argument("--synthetic", nargs="+", choices=list(SYNTHETIC_DATASETS), default=list(SYNTHETIC_DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--runs", type=int, default=10, help="repetitions per method (default 10)")
    parser.add_argument("--seed", type=int, default=42, help="seed of the first run (default 42)")
    parser.add_argument("--trees", type=int, default=100, help="number of trees t (default 100)")
    parser.add_argument("--psi", type=int, default=256, help="sub-sampling size psi (default 256)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="stratified sub-sample of each benchmark, for quick runs (default: full data)")
    parser.add_argument("--scaling", choices=["zscore", "minmax", "none"], default="zscore",
                        help="per-attribute scaling of the benchmarks before every method (default zscore)")
    parser.add_argument("--no-benchmarks", action="store_true", help="run only the synthetic part")
    parser.add_argument("--no-plot", action="store_true", help="skip the score maps")
    parser.add_argument("--output-prefix", default="eif_comparison", help="prefix of the output files")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = RESULTS_DIR / args.output_prefix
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
    # Phần 1: dữ liệu tự sinh, cố định seed sinh dữ liệu là 0 để mọi lần chạy dùng cùng một bộ
    for name in args.synthetic:
        X, y = SYNTHETIC_DATASETS[name](seed=0)
        config["datasets_used"][name] = {"n": int(X.shape[0]), "d": int(X.shape[1]), "anomalies": int(y.sum())}
        run_dataset(name, "synthetic", X, y, args, rows)
        if not args.no_plot:
            plot_score_maps(RESULTS_DIR / f"eif_scoremap_{name}.png", name, X, y, args.trees, args.psi, args.seed)
        write_csv(Path(f"{prefix}_runs.csv"), RUN_FIELDS, rows)

    # Phần 2: benchmark
    if not args.no_benchmarks:
        for dataset in args.datasets:
            if not benchmark_path(dataset).exists():
                print(f"[skip] {dataset}: not downloaded")
                continue
            X, y = load_benchmark(dataset)
            if args.max_samples:  # chỉ dùng khi chạy thử nhanh
                X, y = stratified_subsample(X, y, args.max_samples, np.random.default_rng(args.seed))
            config["datasets_used"][dataset] = {"n": int(X.shape[0]), "d": int(X.shape[1]), "anomalies": int(y.sum())}
            X_scaled = scale_features(X, args.scaling)
            run_dataset(dataset, "benchmark", X_scaled, y, args, rows,
                        X_unscaled=X if args.scaling != "none" else None)
            write_csv(Path(f"{prefix}_runs.csv"), RUN_FIELDS, rows)  # ghi sau mỗi bộ để không mất kết quả nếu bị ngắt

    summary = summarize(rows)
    config["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_csv(Path(f"{prefix}_summary.csv"), SUMMARY_FIELDS, summary)
    write_markdown(Path(f"{prefix}_summary.md"), summary, config)
    Path(f"{prefix}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
