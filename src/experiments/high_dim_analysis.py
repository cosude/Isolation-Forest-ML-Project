"""
Reproduce Experiment 5.3 of Liu et al. (2008): High-Dimensional Data Analysis.

Evaluates Kurtosis-based per-tree subspace selection for Isolation Forest on
Mammography and Annthyroid augmented with 506 uniform [0, 1] noise attributes
(512 total attributes), and compares against clean-data Isolation Forest and
a noisy 512-dimensional kNN distance baseline (ORCA substitute).

Outputs written to data/results/ (configurable via --output-dir / --output-prefix):
* <prefix>_runs.csv: per-run raw ROC-AUC and timing measurements;
* <prefix>_summary.csv: aggregated statistics per (dataset, method, subspace_size);
* <prefix>_summary.md: human-readable comparison report with Markdown tables;
* <prefix>_config.json: experiment configuration and host environment metadata.

Usage (from repository root):
    python -m src.experiments.high_dim_analysis
    python -m src.experiments.high_dim_analysis --datasets mammography --subspace-sizes 2 6 64 --runs 2 --output-prefix quick_hd
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from src.algorithms import build_itree, train_iforest
from src.experiments.common import (
    PAPER_DATASETS,
    RESULTS_DIR,
    benchmark_path,
    iforest_scores,
    load_benchmark,
    stratified_subsample,
)
from src.structures import ExternalNode, InternalNode, IsolationForest, Node

DEFAULT_DATASETS = ["mammography", "annthyroid"]
DEFAULT_SUBSPACE_SIZES = [2, 4, 6, 8, 16, 32, 64, 128, 256, 512]
METHODS = ["iforest_clean", "iforest_kurtosis", "knn_noisy"]
METHOD_LABELS = {
    "iforest_clean": "iForest (clean original)",
    "iforest_kurtosis": "iForest + Kurtosis (noisy)",
    "knn_noisy": "kNN distance (noisy, ORCA substitute)",
}
RANDOMIZED = {"iforest_clean", "iforest_kurtosis"}

RUN_FIELDS = [
    "dataset",
    "method",
    "subspace_size",
    "run",
    "seed",
    "n",
    "d_original",
    "d_noise",
    "d_total",
    "auc",
    "train_s",
    "eval_s",
    "total_s",
]
SUMMARY_FIELDS = [
    "dataset",
    "method",
    "subspace_size",
    "runs",
    "n",
    "d_original",
    "d_noise",
    "d_total",
    "auc_mean",
    "auc_std",
    "auc_diff_vs_clean",
    "train_mean_s",
    "eval_mean_s",
    "time_mean_s",
]


@dataclass(slots=True)
class KurtosisIsolationForest:
    """Isolation Forest whose trees split only on per-subsample top-k Kurtosis features."""

    forest: IsolationForest
    subspace_size: int
    selected_attributes: list[np.ndarray] = field(default_factory=list)


def augment_with_noise(
    X: np.ndarray,
    n_noise: int = 506,
    noise_seed: int = 12345,
) -> np.ndarray:
    """Append `n_noise` independent uniform [0, 1] attributes to `X` deterministically."""
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X.shape}")
    if n_noise < 0:
        raise ValueError(f"n_noise must be non-negative, got {n_noise}")

    base = X.astype(np.float64, copy=True)
    if n_noise == 0:
        return base

    rng = np.random.default_rng(noise_seed)
    noise = rng.uniform(0.0, 1.0, size=(X.shape[0], n_noise))
    return np.hstack([base, noise])


def compute_kurtosis(X_sub: np.ndarray) -> np.ndarray:
    """Compute univariate excess Kurtosis per column, safely handling zero-variance columns."""
    if X_sub.ndim != 2:
        raise ValueError(f"Expected 2D array for X_sub, got shape {X_sub.shape}")
    n_samples, n_features = X_sub.shape
    if n_features == 0:
        raise ValueError("X_sub must have at least one attribute")
    if n_samples <= 1:
        return np.full(n_features, -3.0, dtype=np.float64)

    X_arr = np.asarray(X_sub, dtype=np.float64)
    # Detect constant columns explicitly before subtracting mean to avoid float roundoff noise.
    is_constant = X_arr.max(axis=0) == X_arr.min(axis=0)
    centered = X_arr - X_arr.mean(axis=0)
    var = np.mean(centered**2, axis=0)
    m4 = np.mean(centered**4, axis=0)
    denom = var * var

    valid = (~is_constant) & (denom > 0.0) & np.isfinite(denom) & np.isfinite(m4)
    kurt = np.empty(n_features, dtype=np.float64)
    if valid.any():
        kurt[valid] = (m4[valid] / denom[valid]) - 3.0
        fallback = min(-3.0, float(np.min(kurt[valid])) - 1.0)
    else:
        fallback = -3.0

    kurt[~valid] = fallback
    return kurt


def select_top_k_kurtosis(
    X_sub: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Rank attributes by univariate Kurtosis descending and return top-k indices."""
    if X_sub.ndim != 2:
        raise ValueError(f"Expected 2D array for X_sub, got shape {X_sub.shape}")
    n_features = X_sub.shape[1]
    if k <= 0 or k > n_features:
        raise ValueError(f"subspace_size k must satisfy 1 <= k <= {n_features}, got {k}")

    scores = compute_kurtosis(X_sub)
    tie_breaker = rng.random(n_features)
    order = np.lexsort((-tie_breaker, -scores))
    return order[:k].astype(np.int64)


def _remap_split_attributes(node: Node, selected_attrs: np.ndarray) -> None:
    """Remap local subspace attribute indices in a built iTree to global feature indices."""
    if isinstance(node, ExternalNode):
        return
    if isinstance(node, InternalNode):
        node.split_att = int(selected_attrs[node.split_att])
        _remap_split_attributes(node.left, selected_attrs)
        _remap_split_attributes(node.right, selected_attrs)


def train_kurtosis_iforest(
    X: np.ndarray,
    subspace_size: int,
    num_trees: int = 100,
    subsample_size: int = 256,
    random_seed: int | None = None,
) -> KurtosisIsolationForest:
    """Train an Isolation Forest where each tree uses its own top-k Kurtosis subspace."""
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X.shape}")
    n_samples, n_features = X.shape
    if n_samples <= 0 or n_features <= 0:
        raise ValueError(f"X must be non-empty, got shape {X.shape}")
    if num_trees < 1:
        raise ValueError(f"num_trees must be >= 1, got {num_trees}")
    if subsample_size < 1:
        raise ValueError(f"subsample_size must be >= 1, got {subsample_size}")
    if subspace_size <= 0 or subspace_size > n_features:
        raise ValueError(
            f"subspace_size must satisfy 1 <= subspace_size <= {n_features}, got {subspace_size}"
        )

    effective_psi = min(subsample_size, n_samples)
    forest = IsolationForest(
        num_trees=num_trees,
        subsample_size=effective_psi,
        random_seed=random_seed,
    )
    rng = np.random.default_rng(random_seed)
    height_limit = forest.height_limit
    selected_attributes: list[np.ndarray] = []

    for _ in range(num_trees):
        indices = rng.choice(n_samples, size=effective_psi, replace=False)
        X_sub = X[indices]
        selected = select_top_k_kurtosis(X_sub, subspace_size, rng)
        tree = build_itree(X_sub[:, selected], height_limit=height_limit, rng=rng)
        _remap_split_attributes(tree.root, selected)
        forest.trees.append(tree)
        selected_attributes.append(selected)

    return KurtosisIsolationForest(
        forest=forest,
        subspace_size=subspace_size,
        selected_attributes=selected_attributes,
    )


def evaluate_kurtosis_iforest(model: KurtosisIsolationForest, X: np.ndarray) -> np.ndarray:
    """Compute anomaly scores for `X` using a trained KurtosisIsolationForest."""
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X.shape}")
    return iforest_scores(model.forest, X)


def run_iforest_clean(
    X_clean: np.ndarray,
    trees: int,
    psi: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Run baseline Isolation Forest on original uncorrupted attributes."""
    start = time.perf_counter()
    forest = train_iforest(X_clean, num_trees=trees, subsample_size=psi, random_seed=seed)
    trained = time.perf_counter()
    scores = iforest_scores(forest, X_clean)
    return scores, trained - start, time.perf_counter() - trained


def run_iforest_kurtosis(
    X_noisy: np.ndarray,
    subspace_size: int,
    trees: int,
    psi: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Run Kurtosis-selected Isolation Forest on noisy attributes for one subspace size."""
    start = time.perf_counter()
    model = train_kurtosis_iforest(
        X_noisy,
        subspace_size=subspace_size,
        num_trees=trees,
        subsample_size=psi,
        random_seed=seed,
    )
    trained = time.perf_counter()
    scores = evaluate_kurtosis_iforest(model, X_noisy)
    return scores, trained - start, time.perf_counter() - trained


def run_knn_noisy(X_noisy: np.ndarray, knn_k: int) -> tuple[np.ndarray, float, float]:
    """Run k-nearest-neighbor distance baseline (ORCA substitute) on noisy attributes."""
    start = time.perf_counter()
    index = NearestNeighbors(n_neighbors=knn_k + 1, n_jobs=1).fit(X_noisy)
    trained = time.perf_counter()
    distances, _ = index.kneighbors(X_noisy)
    scores = distances[:, 1:].mean(axis=1)
    return scores, trained - start, time.perf_counter() - trained


def validate_subspace_sizes(subspace_sizes: list[int], max_dim: int | None = None) -> list[int]:
    """Validate and sort unique subspace sizes, rejecting non-positive or out-of-bounds values."""
    if not subspace_sizes:
        raise ValueError("subspace_sizes must not be empty")
    for k in subspace_sizes:
        if k <= 0:
            raise ValueError(f"All subspace sizes must be positive integers, got {k}")
        if max_dim is not None and k > max_dim:
            raise ValueError(
                f"Subspace size {k} exceeds dataset total dimensionality ({max_dim})"
            )
    return sorted(set(subspace_sizes))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Write rows to a UTF-8 CSV file with the specified column order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _group_sort_key(item: tuple[str, str, int | str]) -> tuple[int, int, int]:
    dataset, method, subspace_size = item
    dataset_order = list(PAPER_DATASETS).index(dataset) if dataset in PAPER_DATASETS else len(PAPER_DATASETS)
    method_order = METHODS.index(method) if method in METHODS else len(METHODS)
    subspace_order = int(subspace_size) if subspace_size != "" else -1
    return (dataset_order, method_order, subspace_order)


def summarize(rows: list[dict]) -> list[dict]:
    """Aggregate per-run metrics by (dataset, method, subspace_size) and compute clean delta."""
    clean_auc_by_dataset: dict[str, float] = {}
    for dataset in {r["dataset"] for r in rows}:
        clean_rows = [r for r in rows if r["dataset"] == dataset and r["method"] == "iforest_clean"]
        if clean_rows:
            clean_auc_by_dataset[dataset] = float(np.mean([r["auc"] for r in clean_rows]))

    keys = sorted(
        {(r["dataset"], r["method"], r["subspace_size"]) for r in rows},
        key=_group_sort_key,
    )
    summary: list[dict] = []
    for dataset, method, subspace_size in keys:
        group = [
            r
            for r in rows
            if r["dataset"] == dataset
            and r["method"] == method
            and r["subspace_size"] == subspace_size
        ]
        aucs = np.array([r["auc"] for r in group], dtype=float)
        trains = np.array([r["train_s"] for r in group], dtype=float)
        evals = np.array([r["eval_s"] for r in group], dtype=float)
        totals = np.array([r["total_s"] for r in group], dtype=float)
        auc_mean = float(aucs.mean())
        clean_ref = clean_auc_by_dataset.get(dataset)
        auc_diff = None if clean_ref is None else round(auc_mean - clean_ref, 4)

        summary.append(
            {
                "dataset": dataset,
                "method": method,
                "subspace_size": subspace_size,
                "runs": len(group),
                "n": group[0]["n"],
                "d_original": group[0]["d_original"],
                "d_noise": group[0]["d_noise"],
                "d_total": group[0]["d_total"],
                "auc_mean": round(auc_mean, 4),
                "auc_std": round(float(aucs.std(ddof=1)), 4) if len(group) > 1 else 0.0,
                "auc_diff_vs_clean": auc_diff,
                "train_mean_s": round(float(trains.mean()), 4),
                "eval_mean_s": round(float(evals.mean()), 4),
                "time_mean_s": round(float(totals.mean()), 4),
            }
        )
    return summary


def _fmt(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def write_markdown(path: Path, summary: list[dict], config: dict) -> None:
    """Write a human-readable Markdown comparison report suitable for the project report."""
    lines = [
        "# Experiment 5.3: High-Dimensional Data Analysis (Kurtosis Subspace Selection)",
        "",
        (
            f"Generated on {config['started_at']} with {config['runs']} run(s) for randomized methods, "
            f"`t={config['trees']}`, `psi={config['psi']}`, `d_noise={config['noise_dims']}` "
            f"(noise seed `{config['noise_seed']}`), `knn_k={config['knn_k']}`"
            + (
                f", stratified sub-sample of at most {config['max_samples']} instances per dataset."
                if config["max_samples"]
                else "."
            )
        ),
        "",
        "## Key Findings",
        "",
    ]

    datasets_in_summary = sorted(
        {row["dataset"] for row in summary},
        key=lambda d: list(PAPER_DATASETS).index(d) if d in PAPER_DATASETS else len(PAPER_DATASETS),
    )
    for dataset in datasets_in_summary:
        ds_name = PAPER_DATASETS[dataset]["name"] if dataset in PAPER_DATASETS else dataset
        ds_rows = [r for r in summary if r["dataset"] == dataset]
        clean_row = next((r for r in ds_rows if r["method"] == "iforest_clean"), None)
        kurt_rows = [r for r in ds_rows if r["method"] == "iforest_kurtosis"]
        knn_row = next((r for r in ds_rows if r["method"] == "knn_noisy"), None)
        parts: list[str] = []
        if clean_row:
            parts.append(
                f"clean iForest AUC = {_fmt(clean_row['auc_mean'], 4)} ({_fmt(clean_row['time_mean_s'], 3)} s)"
            )
        if kurt_rows:
            best_row = max(kurt_rows, key=lambda r: r["auc_mean"])
            max_k_row = max(kurt_rows, key=lambda r: int(r["subspace_size"]))
            parts.append(
                f"peak Kurtosis iForest at k={best_row['subspace_size']}: AUC = {_fmt(best_row['auc_mean'], 4)} "
                f"({_fmt(best_row['time_mean_s'], 3)} s)"
            )
            parts.append(
                f"unreduced k={max_k_row['subspace_size']}: AUC = {_fmt(max_k_row['auc_mean'], 4)} "
                f"({_fmt(max_k_row['time_mean_s'], 3)} s)"
            )
        if knn_row:
            parts.append(
                f"noisy kNN AUC = {_fmt(knn_row['auc_mean'], 4)} ({_fmt(knn_row['time_mean_s'], 3)} s)"
            )
        lines.append(f"- **{ds_name}**: " + "; ".join(parts) + ".")

    lines += [
        "",
        "## AUC Comparison",
        "",
        "| Dataset | Method | Subspace (k) | n | d_total | AUC | Diff vs Clean iForest |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        ds_name = PAPER_DATASETS[row["dataset"]]["name"] if row["dataset"] in PAPER_DATASETS else row["dataset"]
        k_str = "-" if row["subspace_size"] == "" else str(row["subspace_size"])
        auc_str = _fmt(row["auc_mean"], 4)
        if row["runs"] > 1:
            auc_str += f" ± {row['auc_std']:.4f}"
        diff_str = "NA" if row["auc_diff_vs_clean"] is None else f"{row['auc_diff_vs_clean']:+.4f}"
        d_used = row["d_original"] if row["method"] == "iforest_clean" else row["d_total"]
        lines.append(
            f"| {ds_name} | {METHOD_LABELS[row['method']]} | {k_str} | {row['n']} | "
            f"{d_used} | {auc_str} | {diff_str} |"
        )

    lines += [
        "",
        "## Processing Time (seconds)",
        "",
        "| Dataset | Method | Subspace (k) | Train + Selection (s) | Evaluation (s) | Total (s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        ds_name = PAPER_DATASETS[row["dataset"]]["name"] if row["dataset"] in PAPER_DATASETS else row["dataset"]
        k_str = "-" if row["subspace_size"] == "" else str(row["subspace_size"])
        lines.append(
            f"| {ds_name} | {METHOD_LABELS[row['method']]} | {k_str} | "
            f"{_fmt(row['train_mean_s'], 4)} | {_fmt(row['eval_mean_s'], 4)} | {_fmt(row['time_mean_s'], 4)} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce Experiment 5.3 (High-Dimensional Data Analysis) of Liu et al. (2008)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(PAPER_DATASETS),
        default=DEFAULT_DATASETS,
        help="benchmark datasets to evaluate (default: mammography annthyroid)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=METHODS,
        help="methods to run (default: all)",
    )
    parser.add_argument(
        "--subspace-sizes",
        nargs="+",
        type=int,
        default=DEFAULT_SUBSPACE_SIZES,
        help="subspace sizes k for Kurtosis iForest (default: 2 4 6 8 16 32 64 128 256 512)",
    )
    parser.add_argument(
        "--noise-dims",
        type=int,
        default=506,
        help="number of uniform [0, 1] noise attributes to append (default: 506)",
    )
    parser.add_argument(
        "--noise-seed",
        type=int,
        default=12345,
        help="random seed for synthetic noise generation (default: 12345)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="repetitions of randomized methods (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed of the first run (default: 42)",
    )
    parser.add_argument(
        "--trees",
        type=int,
        default=100,
        help="number of trees t (default: 100)",
    )
    parser.add_argument(
        "--psi",
        type=int,
        default=256,
        help="sub-sampling size psi (default: 256)",
    )
    parser.add_argument(
        "--knn-k",
        type=int,
        default=5,
        help="neighbors k for the distance-based baseline (default: 5)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="stratified sub-sample of each dataset for quick checks (default: full data)",
    )
    parser.add_argument(
        "--output-prefix",
        default="high_dim_analysis",
        help="prefix of the output files (default: high_dim_analysis)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help="directory where result artifacts are saved (default: data/results)",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> list[int]:
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    if args.trees < 1:
        raise ValueError(f"--trees must be >= 1, got {args.trees}")
    if args.psi < 1:
        raise ValueError(f"--psi must be >= 1, got {args.psi}")
    if args.knn_k < 1:
        raise ValueError(f"--knn-k must be >= 1, got {args.knn_k}")
    if args.noise_dims < 0:
        raise ValueError(f"--noise-dims must be >= 0, got {args.noise_dims}")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError(f"--max-samples must be >= 1, got {args.max_samples}")
    return validate_subspace_sizes(args.subspace_sizes)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    subspace_sizes = _validate_args(args)

    output_dir = Path(args.output_dir)
    prefix = output_dir / args.output_prefix

    config = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        **{
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
        "subspace_sizes": subspace_sizes,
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
        ds_path = benchmark_path(dataset)
        if not ds_path.exists():
            print(
                f"[skip] {dataset}: benchmark file not found at {ds_path}. "
                f"Run `python -m src.experiments.download_datasets --datasets {dataset}` first."
            )
            continue

        X_clean, y = load_benchmark(dataset)
        if args.max_samples is not None:
            X_clean, y = stratified_subsample(
                X_clean, y, args.max_samples, np.random.default_rng(args.seed)
            )
        X_noisy = augment_with_noise(X_clean, n_noise=args.noise_dims, noise_seed=args.noise_seed)
        n, d_original = X_clean.shape
        d_total = X_noisy.shape[1]

        if "iforest_kurtosis" in args.methods:
            validate_subspace_sizes(subspace_sizes, max_dim=d_total)

        config["datasets_used"][dataset] = {
            "n": n,
            "d_original": d_original,
            "d_noise": args.noise_dims,
            "d_total": d_total,
            "anomalies": int(y.sum()),
        }
        ds_label = PAPER_DATASETS[dataset]["name"] if dataset in PAPER_DATASETS else dataset
        print(
            f"\n=== {ds_label} (n={n}, d_original={d_original}, "
            f"d_noise={args.noise_dims}, d_total={d_total}, anomalies={int(y.sum())})"
        )

        if "iforest_clean" in args.methods:
            aucs, totals = [], []
            for run in range(args.runs):
                seed = args.seed + run
                scores, train_s, eval_s = run_iforest_clean(X_clean, args.trees, args.psi, seed)
                auc = float(roc_auc_score(y, scores))
                total_s = train_s + eval_s
                rows.append(
                    {
                        "dataset": dataset,
                        "method": "iforest_clean",
                        "subspace_size": "",
                        "run": run,
                        "seed": seed,
                        "n": n,
                        "d_original": d_original,
                        "d_noise": args.noise_dims,
                        "d_total": d_total,
                        "auc": round(auc, 6),
                        "train_s": round(train_s, 6),
                        "eval_s": round(eval_s, 6),
                        "total_s": round(total_s, 6),
                    }
                )
                aucs.append(auc)
                totals.append(total_s)
            spread = f" +/- {np.std(aucs, ddof=1):.4f}" if args.runs > 1 else ""
            print(
                f"  {METHOD_LABELS['iforest_clean']:<38} AUC {np.mean(aucs):.4f}{spread}   "
                f"time {np.mean(totals):.3f} s"
            )

        if "iforest_kurtosis" in args.methods:
            for k in subspace_sizes:
                aucs, totals = [], []
                for run in range(args.runs):
                    seed = args.seed + run
                    scores, train_s, eval_s = run_iforest_kurtosis(
                        X_noisy, k, args.trees, args.psi, seed
                    )
                    auc = float(roc_auc_score(y, scores))
                    total_s = train_s + eval_s
                    rows.append(
                        {
                            "dataset": dataset,
                            "method": "iforest_kurtosis",
                            "subspace_size": k,
                            "run": run,
                            "seed": seed,
                            "n": n,
                            "d_original": d_original,
                            "d_noise": args.noise_dims,
                            "d_total": d_total,
                            "auc": round(auc, 6),
                            "train_s": round(train_s, 6),
                            "eval_s": round(eval_s, 6),
                            "total_s": round(total_s, 6),
                        }
                    )
                    aucs.append(auc)
                    totals.append(total_s)
                spread = f" +/- {np.std(aucs, ddof=1):.4f}" if args.runs > 1 else ""
                print(
                    f"  {METHOD_LABELS['iforest_kurtosis'] + f' (k={k})':<38} "
                    f"AUC {np.mean(aucs):.4f}{spread}   time {np.mean(totals):.3f} s"
                )

        if "knn_noisy" in args.methods:
            scores, train_s, eval_s = run_knn_noisy(X_noisy, args.knn_k)
            auc = float(roc_auc_score(y, scores))
            total_s = train_s + eval_s
            rows.append(
                {
                    "dataset": dataset,
                    "method": "knn_noisy",
                    "subspace_size": "",
                    "run": 0,
                    "seed": "",
                    "n": n,
                    "d_original": d_original,
                    "d_noise": args.noise_dims,
                    "d_total": d_total,
                    "auc": round(auc, 6),
                    "train_s": round(train_s, 6),
                    "eval_s": round(eval_s, 6),
                    "total_s": round(total_s, 6),
                }
            )
            print(
                f"  {METHOD_LABELS['knn_noisy']:<38} AUC {auc:.4f}   time {total_s:.3f} s"
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(Path(f"{prefix}_runs.csv"), RUN_FIELDS, rows)

    if not config["datasets_used"]:
        missing = ", ".join(args.datasets)
        raise FileNotFoundError(
            f"None of the requested benchmark datasets ({missing}) were found. "
            f"Run `python -m src.experiments.download_datasets --datasets { ' '.join(args.datasets) }` first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    config["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_csv(Path(f"{prefix}_summary.csv"), SUMMARY_FIELDS, summary)
    write_markdown(Path(f"{prefix}_summary.md"), summary, config)
    Path(f"{prefix}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nResults written to {output_dir}")


if __name__ == "__main__":
    main()
