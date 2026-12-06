"""
Tái lập Thí nghiệm 5.2 của bài báo: ảnh hưởng của kích thước mẫu con psi tới AUC và thời gian xử lý.

Bài báo dùng hai bộ lớn nhất (Http, ForestCover), giữ t = 100 cây và cho
psi = 2, 4, 8, ..., 32768 (Hình 6). Kết luận của bài báo:
* AUC gần tối ưu từ psi = 128 với Http và psi = 512 với ForestCover;
* sau mốc đó AUC chỉ dao động khoảng +/-0.0014 (Http) và +/-0.023 (ForestCover);
* thời gian xử lý tăng rất ít khi psi tăng từ 4 tới 8192.

Kết quả trong data/results/:
* efficiency_runs.csv: AUC và thời gian của từng lần chạy;
* efficiency_summary.csv và .md: trung bình theo (bộ dữ liệu, phương pháp, psi), đặt cạnh kết luận của bài báo;
* efficiency_<bộ dữ liệu>.png: hình tương tự Hình 6 (AUC trục trái, thời gian trục phải);
* efficiency_config.json: tham số, phiên bản thư viện và cấu hình máy.

Cách chạy (từ thư mục gốc của repo)::
    python -m src.experiments.efficiency_analysis
    python -m src.experiments.efficiency_analysis --runs 3 --psi-max 4096
    python -m src.experiments.efficiency_analysis --methods sklearn_iforest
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
from sklearn.metrics import roc_auc_score

from src.algorithms import train_iforest
from src.experiments.common import (
    PAPER_DATASETS,
    RESULTS_DIR,
    benchmark_path,
    iforest_scores,
    load_benchmark,
    stratified_subsample,
)

DATASETS = ["http", "forestcover"]  # hai bộ lớn nhất, như mục 5.2 của bài báo
METHODS = ["iforest", "sklearn_iforest"]
METHOD_LABELS = {
    "iforest": "iForest (this repository)",
    "sklearn_iforest": "iForest (scikit-learn)",
}

# Các con số bài báo nêu trong mục 5.2
PAPER_CONVERGED_PSI = {"http": 128, "forestcover": 512}  # psi mà AUC gần tối ưu
PAPER_AUC_VARIATION = {"http": 0.0014, "forestcover": 0.023}  # dao động AUC sau mốc trên

RUN_FIELDS = ["dataset", "method", "psi", "run", "seed", "n", "d", "auc", "train_s", "eval_s", "total_s"]
SUMMARY_FIELDS = ["dataset", "method", "psi", "psi_fraction", "runs", "auc_mean", "auc_std",
                  "train_mean_s", "eval_mean_s", "total_mean_s"]


# Các hàm run_* cùng trả về (điểm số, thời gian huấn luyện, thời gian đánh giá),
# điểm số càng cao thì càng bất thường

def run_iforest(X, psi, trees, seed):
    start = time.perf_counter()
    forest = train_iforest(X, num_trees=trees, subsample_size=psi, random_seed=seed)
    trained = time.perf_counter()
    scores = iforest_scores(forest, X)
    return scores, trained - start, time.perf_counter() - trained


def run_sklearn_iforest(X, psi, trees, seed):
    model = SklearnIsolationForest(n_estimators=trees, max_samples=min(psi, X.shape[0]),
                                   random_state=seed, n_jobs=1)
    start = time.perf_counter()
    model.fit(X)
    trained = time.perf_counter()
    scores = -model.score_samples(X)  # scikit-learn cho điểm càng nhỏ càng bất thường nên đổi dấu
    return scores, trained - start, time.perf_counter() - trained


RUNNERS = {"iforest": run_iforest, "sklearn_iforest": run_sklearn_iforest}


def psi_grid(psi_min: int, psi_max: int) -> list[int]:
    grid, psi = [], psi_min
    while psi <= psi_max:
        grid.append(psi)
        psi *= 2
    return grid


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# Gộp các lần chạy theo (bộ dữ liệu, phương pháp, psi)
def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    keys = sorted({(r["dataset"], r["method"], r["psi"]) for r in rows},
                  key=lambda k: (DATASETS.index(k[0]) if k[0] in DATASETS else 99, METHODS.index(k[1]), k[2]))
    for dataset, method, psi in keys:
        group = [r for r in rows if (r["dataset"], r["method"], r["psi"]) == (dataset, method, psi)]
        aucs = np.array([r["auc"] for r in group], dtype=float)
        summary.append({
            "dataset": dataset,
            "method": method,
            "psi": psi,
            "psi_fraction": round(psi / group[0]["n"], 6),  # tỉ lệ psi so với kích thước dữ liệu
            "runs": len(group),
            "auc_mean": round(float(aucs.mean()), 4),
            "auc_std": round(float(aucs.std(ddof=1)), 4) if len(group) > 1 else 0.0,
            "train_mean_s": round(float(np.mean([r["train_s"] for r in group])), 4),
            "eval_mean_s": round(float(np.mean([r["eval_s"] for r in group])), 4),
            "total_mean_s": round(float(np.mean([r["total_s"] for r in group])), 4),
        })
    return summary


# Các đại lượng để so với kết luận của bài báo, tính cho một (bộ dữ liệu, phương pháp)
def convergence_stats(curve: list[dict], dataset: str, tolerance: float) -> dict:
    best = max(row["auc_mean"] for row in curve)
    # psi nhỏ nhất mà AUC cách AUC tốt nhất không quá tolerance
    near_optimal = next(row["psi"] for row in curve if row["auc_mean"] >= best - tolerance)
    stats = {"best_auc": best, "near_optimal_psi": near_optimal, "variation_after_paper_psi": None}
    paper_psi = PAPER_CONVERGED_PSI.get(dataset)
    after = [row["auc_mean"] for row in curve if paper_psi is not None and row["psi"] >= paper_psi]
    if len(after) > 1:
        stats["variation_after_paper_psi"] = round((max(after) - min(after)) / 2, 4)  # nửa biên độ, tức +/-
    return stats


def _fmt(value, digits=3):
    return "NA" if value is None else f"{value:.{digits}f}"


# Ghi bảng Markdown để đưa vào báo cáo
def write_markdown(path: Path, summary: list[dict], config: dict) -> None:
    tol = config["tolerance"]
    lines = [
        "# Experiment 5.2: efficiency analysis (sub-sampling size psi)",
        "",
        f"Generated on {config['started_at']} with t = {config['trees']} trees and {config['runs']} run(s) per psi"
        + (f", stratified sub-sample of at most {config['max_samples']} instances per dataset."
           if config["max_samples"] else "."),
        "",
        "## Comparison with the claims of Section 5.2",
        "",
        f"Near-optimal psi: smallest psi whose mean AUC is within {tol} of the best mean AUC. "
        "AUC variation: half of the range of mean AUC for psi at or above the paper's near-optimal psi.",
        "",
        "| Dataset | Method | Best AUC | Near-optimal psi (ours) | Near-optimal psi (paper) "
        "| AUC variation (ours) | AUC variation (paper) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, method in _curves(summary):
        curve = [r for r in summary if r["dataset"] == dataset and r["method"] == method]
        stats = convergence_stats(curve, dataset, tol)
        lines.append(
            f"| {PAPER_DATASETS[dataset]['name']} | {METHOD_LABELS[method]} | {stats['best_auc']:.3f} | "
            f"{stats['near_optimal_psi']} | {PAPER_CONVERGED_PSI.get(dataset, 'NA')} | "
            f"±{_fmt(stats['variation_after_paper_psi'], 4)} | ±{PAPER_AUC_VARIATION.get(dataset, 'NA')} |"
        )
    for dataset, method in _curves(summary):
        lines += [
            "",
            f"## {PAPER_DATASETS[dataset]['name']} - {METHOD_LABELS[method]}",
            "",
            "| psi | psi / n | AUC | Train (s) | Evaluation (s) | Total (s) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for row in summary:
            if row["dataset"] != dataset or row["method"] != method:
                continue
            auc = f"{row['auc_mean']:.4f}" + (f" ± {row['auc_std']:.4f}" if row["runs"] > 1 else "")
            lines.append(f"| {row['psi']} | {row['psi_fraction']:.5f} | {auc} | {row['train_mean_s']:.3f} | "
                         f"{row['eval_mean_s']:.3f} | {row['total_mean_s']:.3f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _curves(summary: list[dict]) -> list[tuple[str, str]]:
    return list(dict.fromkeys((r["dataset"], r["method"]) for r in summary))


# Vẽ hình giống Hình 6: AUC (đường liền, trục trái) và thời gian (đường nét đứt, trục phải) theo psi
def plot_dataset(path: Path, dataset: str, summary: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax_auc = plt.subplots(figsize=(6, 4))
    ax_time = ax_auc.twinx()
    colors = {"iforest": "tab:blue", "sklearn_iforest": "tab:orange"}
    for method in METHODS:
        curve = [r for r in summary if r["dataset"] == dataset and r["method"] == method]
        if not curve:
            continue
        psi = [r["psi"] for r in curve]
        auc = np.array([r["auc_mean"] for r in curve])
        std = np.array([r["auc_std"] for r in curve])
        ax_auc.plot(psi, auc, "-o", ms=3, color=colors[method], label=f"AUC, {METHOD_LABELS[method]}")
        ax_auc.fill_between(psi, auc - std, auc + std, color=colors[method], alpha=0.15)
        ax_time.plot(psi, [r["total_mean_s"] for r in curve], "--s", ms=3, color=colors[method],
                     label=f"Time, {METHOD_LABELS[method]}")
    paper_psi = PAPER_CONVERGED_PSI.get(dataset)
    if paper_psi:
        ax_auc.axvline(paper_psi, color="gray", lw=0.8, ls=":")
    ax_auc.set_xscale("log", base=2)
    ax_auc.set_xlabel(r"Sub-sampling size $\psi$")
    ax_auc.set_ylabel("AUC")
    ax_time.set_ylabel("Processing time (s)")
    ax_auc.set_title(PAPER_DATASETS[dataset]["name"])
    handles = ax_auc.get_legend_handles_labels()[0] + ax_time.get_legend_handles_labels()[0]
    labels = ax_auc.get_legend_handles_labels()[1] + ax_time.get_legend_handles_labels()[1]
    ax_auc.legend(handles, labels, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Experiment 5.2 of Liu et al. (2008).")
    parser.add_argument("--datasets", nargs="+", choices=list(PAPER_DATASETS), default=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--runs", type=int, default=5, help="repetitions for each psi (default 5)")
    parser.add_argument("--seed", type=int, default=42, help="seed of the first run (default 42)")
    parser.add_argument("--trees", type=int, default=100, help="number of trees t (default 100)")
    parser.add_argument("--psi-min", type=int, default=2, help="smallest psi (default 2)")
    parser.add_argument("--psi-max", type=int, default=32768, help="largest psi (default 32768)")
    parser.add_argument("--tolerance", type=float, default=0.01,
                        help="AUC gap to the best AUC that still counts as near-optimal (default 0.01)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="stratified sub-sample of each dataset, for quick runs (default: full data)")
    parser.add_argument("--no-plot", action="store_true", help="skip the figures")
    parser.add_argument("--output-prefix", default="efficiency", help="prefix of the output files")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = RESULTS_DIR / args.output_prefix
    grid = psi_grid(args.psi_min, args.psi_max)
    config = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        **{key: value for key, value in vars(args).items()},
        "psi_grid": grid,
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
            print(f"  {METHOD_LABELS[method]}")
            for psi in grid:
                if psi > n:  # không lấy được mẫu con lớn hơn dữ liệu
                    print(f"    psi={psi:<6} skipped (psi > n)")
                    continue
                aucs, totals = [], []
                for run in range(args.runs):
                    seed = args.seed + run
                    scores, train_s, eval_s = RUNNERS[method](X, psi, args.trees, seed)
                    auc = float(roc_auc_score(y, scores))  # nhãn y chỉ dùng ở đây, sau khi đã chấm điểm
                    rows.append({
                        "dataset": dataset, "method": method, "psi": psi, "run": run, "seed": seed,
                        "n": n, "d": d, "auc": round(auc, 6), "train_s": round(train_s, 6),
                        "eval_s": round(eval_s, 6), "total_s": round(train_s + eval_s, 6),
                    })
                    aucs.append(auc)
                    totals.append(train_s + eval_s)
                spread = f" +/- {np.std(aucs, ddof=1):.4f}" if args.runs > 1 else ""
                print(f"    psi={psi:<6} AUC {np.mean(aucs):.4f}{spread}   time {np.mean(totals):.3f} s")
                write_csv(Path(f"{prefix}_runs.csv"), RUN_FIELDS, rows)  # ghi liên tục để không mất kết quả nếu bị ngắt

    summary = summarize(rows)
    config["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_csv(Path(f"{prefix}_summary.csv"), SUMMARY_FIELDS, summary)
    write_markdown(Path(f"{prefix}_summary.md"), summary, config)
    if not args.no_plot:
        for dataset in dict.fromkeys(r["dataset"] for r in summary):
            plot_dataset(Path(f"{prefix}_{dataset}.png"), dataset, summary)
    Path(f"{prefix}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
