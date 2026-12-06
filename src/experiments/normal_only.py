"""Tái lập thí nghiệm 5.4 về huấn luyện iForest bằng dữ liệu bình thường.

Chạy từ thư mục gốc của dự án:
    python -m src.experiments.download_datasets --datasets http forestcover
    python -m src.experiments.normal_only

Kết quả gồm AUC từng lần chia, bảng tổng hợp và cấu hình trong data/results/.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.algorithms import train_iforest
from src.experiments.common import RESULTS_DIR, benchmark_path, iforest_scores, load_benchmark

# Giá trị psi và AUC tương ứng trong mục 5.4 của bài báo.
PAPER_SETTINGS = {
    "http": {
        "mixed": (256, 0.9997),
        "normal_only": (256, 0.9919),
        "normal_only_larger_psi": (8192, 0.9997),
    },
    "forestcover": {
        "mixed": (256, 0.8817),
        "normal_only": (256, 0.8802),
        "normal_only_larger_psi": (512, 0.884),
    },
}


def run_dataset(
    dataset: str,
    X: np.ndarray,
    y: np.ndarray,
    *,
    runs: int,
    seed: int,
    trees: int,
    test_size: float,
) -> list[dict]:
    if y.shape != (len(X),) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{dataset}: expected one binary label (0 or 1) per row")

    rows = []
    indices = np.arange(len(X))
    for run in range(1, runs + 1):
        run_seed = seed + run - 1
        train_indices, test_indices = train_test_split(
            indices, test_size=test_size, random_state=run_seed, stratify=y,
        )
        train_y, test_y = y[train_indices], y[test_indices]
        normal_mask = train_y == 0
        n_train_anomalies = int(train_y.sum())
        n_test_anomalies = int(test_y.sum())
        if n_train_anomalies == 0 or n_test_anomalies in (0, len(test_y)) or normal_mask.sum() < 2:
            raise ValueError(
                f"{dataset}, run {run}: each split needs both classes and training needs "
                "at least two normal rows. Adjust --test-size."
            )

        # Lọc bất thường sau khi chia để cả ba cấu hình dùng chung tập test.
        mixed_train = X[train_indices]
        normal_train = mixed_train[normal_mask]
        test = X[test_indices]

        for condition, (psi, _) in PAPER_SETTINGS[dataset].items():
            train = mixed_train if condition == "mixed" else normal_train
            forest = train_iforest(train, num_trees=trees, subsample_size=psi, random_seed=run_seed)
            scores = iforest_scores(forest, test)
            rows.append({
                "dataset": dataset,
                "condition": condition,
                "run": run,
                "seed": run_seed,
                "psi": psi,
                "effective_psi": forest.subsample_size,
                "n_train": len(train),
                "n_train_anomalies": n_train_anomalies if condition == "mixed" else 0,
                "n_test": len(test),
                "n_test_anomalies": n_test_anomalies,
                "auc": float(roc_auc_score(test_y, scores)),
            })
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    auc_by_condition = defaultdict(list)
    for row in rows:
        auc_by_condition[row["dataset"], row["condition"]].append(row["auc"])

    summary = []
    for (dataset, condition), aucs in auc_by_condition.items():
        psi, paper_auc = PAPER_SETTINGS[dataset][condition]
        mean_auc = mean(aucs)
        summary.append({
            "dataset": dataset,
            "condition": condition,
            "psi": psi,
            "runs": len(aucs),
            "auc_mean": mean_auc,
            "auc_std": stdev(aucs) if len(aucs) > 1 else 0.0,
            "paper_auc": paper_auc,
            "auc_diff": mean_auc - paper_auc,
        })
    return summary


def write_results(output_dir: Path, rows: list[dict], summary: list[dict], config: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        staging_dir = Path(staging)
        for stem, items in (("runs", rows), ("summary", summary)):
            path = staging_dir / f"normal_only_{stem}.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(items[0]))
                writer.writeheader()
                writer.writerows(items)

        config_path = staging_dir / "normal_only_config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for path in staging_dir.iterdir():
            path.replace(output_dir / path.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Reproduce Experiment 5.4 of Liu et al. (2008).")
    parser.add_argument("--datasets", nargs="+", choices=PAPER_SETTINGS, default=list(PAPER_SETTINGS))
    parser.add_argument("--runs", type=int, default=10, help="number of train/test splits (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="seed for the first split and forest (default: 42)")
    parser.add_argument("--trees", type=int, default=100, help="trees in each forest (default: 100)")
    parser.add_argument(
        "--test-size", type=float, default=0.5,
        help="fraction held out for testing (default: 0.5, unspecified in the paper)",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    if args.runs < 1 or args.trees < 1:
        parser.error("--runs and --trees must be positive")
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    if not 0 <= args.seed <= 2**32 - args.runs:
        parser.error("seeds must be in the range 0 to 2**32 - 1")

    datasets = list(dict.fromkeys(args.datasets))
    missing = [dataset for dataset in datasets if not benchmark_path(dataset).is_file()]
    if missing:
        parser.error(
            "Missing benchmarks. Run: python -m src.experiments.download_datasets --datasets "
            + " ".join(missing)
        )

    rows = []
    datasets_used = {}
    for dataset in datasets:
        X, y = load_benchmark(dataset)
        print(f"Running {dataset}: {len(X):,} rows, {args.runs} split(s)", flush=True)
        rows.extend(run_dataset(
            dataset, X, y, runs=args.runs, seed=args.seed, trees=args.trees, test_size=args.test_size,
        ))
        datasets_used[dataset] = {"n": len(X), "d": X.shape[1], "anomalies": int(y.sum())}

    summary = summarize(rows)
    config = {
        "datasets_used": datasets_used,
        "runs": args.runs,
        "seed": args.seed,
        "trees": args.trees,
        "test_size": args.test_size,
        "split_strategy": "stratified random holdout",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    write_results(args.output_dir, rows, summary, config)
    for row in summary:
        print(
            f"{row['dataset']:<12} {row['condition']:<23} psi={row['psi']:<4} "
            f"AUC {row['auc_mean']:.4f} ± {row['auc_std']:.4f} "
            f"(paper: {row['paper_auc']:.4f})"
        )
    print(f"\nResults written to {args.output_dir}")


if __name__ == "__main__":
    main()
