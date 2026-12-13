"""
Bonus Experiment 2: Empirical Evidence for Isolation Forest's Weaknesses.

Directly verifies Limitations 2 and 3 stated in Section 1.7 of the project report
(docs/1_7.tex), complementing Bonus Experiment 1 (EIF vs. iForest for Limitation 1):

Part A (Limitation 2 -- Local Anomalies in Multi-Density Data & High Contamination):
    Generates a 2D dataset with a dense Gaussian cluster A (sigma_1 = 0.5) and a sparse
    Gaussian cluster B (sigma_2 = ratio * sigma_1), injecting local anomalies outside
    cluster A's boundary at distance 1.5 * sigma_1. Sweeps density ratio in {2, 5, 10}
    and contamination ratio in {1%, 10%, 35%}, comparing iForest (t=100, psi=256) and
    LOF (k=10) on AUC-ROC and Recall@k.

Part B (Limitation 3 -- High-Dimensional Noise & Univariate Kurtosis Blind Spot):
    1. Benchmark noise sweep: augments Mammography and Satellite with {0, 50, 200, 500}
       uniform [0, 1] noise dimensions and compares vanilla iForest vs. Kurtosis iForest.
    2. Multivariate correlated anomalies: constructs a dataset where every marginal
       feature follows N(0, 1) (identical theoretical univariate Kurtosis = 0) while
       normal points satisfy x_1 + x_2 ~= 0 (rho = -0.98) and anomalies violate the
       joint constraint (rho = +0.98). Sweeps Gaussian noise dimensions in {0, 10, 50, 200}
       and compares vanilla iForest, Kurtosis iForest (k=2), and LOF (k=10).

Outputs saved to data/results/ (configurable via --output-dir / --output-prefix):
    * <prefix>_multidensity_runs.csv, <prefix>_multidensity_summary.csv
    * <prefix>_noise_runs.csv, <prefix>_noise_summary.csv
    * <prefix>_correlated_runs.csv, <prefix>_correlated_summary.csv
    * <prefix>_summary.md, <prefix>_config.json
    * weakness_multidensity_scatter.png
    * weakness_multidensity_heatmap.png
    * weakness_highdim_correlation.png

Usage (from repository root):
    python -m src.experiments.weakness_evidence
    python -m src.experiments.weakness_evidence --runs 2 --no-plot --output-prefix quick_weakness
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
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor

from src.algorithms import train_iforest
from src.experiments.common import (
    PAPER_DATASETS,
    RESULTS_DIR,
    benchmark_path,
    iforest_scores,
    load_benchmark,
)
from src.experiments.high_dim_analysis import (
    augment_with_noise,
    evaluate_kurtosis_iforest,
    train_kurtosis_iforest,
)

DEFAULT_DENSITY_RATIOS = [2.0, 5.0, 10.0]
DEFAULT_CONTAMINATIONS = [0.01, 0.10, 0.35]
DEFAULT_NOISE_BENCHMARKS = ["mammography", "satellite"]
DEFAULT_NOISE_DIMS = [0, 50, 200, 500]
DEFAULT_CORR_NOISE_DIMS = [0, 10, 50, 200]


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int | None = None) -> float:
    """Fraction of true anomalies captured within the top-k highest anomaly scores."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)
    if y_arr.shape != s_arr.shape or y_arr.ndim != 1:
        raise ValueError(f"Expected 1D arrays of equal length, got {y_arr.shape} and {s_arr.shape}")
    total_anomalies = int(y_arr.sum())
    if total_anomalies == 0:
        raise ValueError("y_true must contain at least one anomaly (label 1)")
    top_k = total_anomalies if k is None else k
    if top_k <= 0 or top_k > y_arr.size:
        raise ValueError(f"k must be in [1, {y_arr.size}], got {top_k}")
    order = np.argsort(s_arr)[::-1][:top_k]
    return float(y_arr[order].sum() / total_anomalies)


def generate_multidensity_data(
    density_ratio: float = 10.0,
    contamination: float = 0.01,
    sigma_dense: float = 0.5,
    n_per_cluster: int = 500,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 2D dense + sparse Gaussian clusters with local anomalies around the dense cluster.

    Cluster A is centered at (0, 0) with std sigma_dense.
    Cluster B is centered at (x_B, 0) with std sigma_sparse = density_ratio * sigma_dense,
    separated cleanly from cluster A.
    Local anomalies are placed at distance 1.5 * sigma_dense outside cluster A's 2.5 * sigma_dense
    boundary (radius 4.0 * sigma_dense with small radial jitter).
    """
    if density_ratio <= 0:
        raise ValueError(f"density_ratio must be positive, got {density_ratio}")
    if not 0.0 < contamination < 1.0:
        raise ValueError(f"contamination must be in (0, 1), got {contamination}")
    if sigma_dense <= 0 or n_per_cluster < 2:
        raise ValueError("sigma_dense must be positive and n_per_cluster >= 2")

    rng = np.random.default_rng(seed)
    sigma_sparse = density_ratio * sigma_dense

    cluster_a = rng.normal(loc=[0.0, 0.0], scale=sigma_dense, size=(n_per_cluster, 2))
    # Place cluster B cleanly separated from cluster A and its local anomaly halo.
    center_b_x = 4.0 * sigma_dense + 3.5 * sigma_sparse + 4.0
    cluster_b = rng.normal(loc=[center_b_x, 0.0], scale=sigma_sparse, size=(n_per_cluster, 2))
    normal = np.vstack([cluster_a, cluster_b])

    n_normal = normal.shape[0]
    n_anomalies = max(1, int(round(n_normal * contamination / (1.0 - contamination))))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_anomalies)
    # Boundary of dense cluster A (~2.5 * sigma_dense) + 1.5 * sigma_dense = 4.0 * sigma_dense.
    radii = 4.0 * sigma_dense + rng.normal(0.0, 0.25 * sigma_dense, size=n_anomalies)
    anomalies = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    X = np.vstack([normal, anomalies]).astype(np.float64)
    y = np.concatenate(
        [np.zeros(n_normal, dtype=np.int8), np.ones(n_anomalies, dtype=np.int8)]
    )
    return X, y


def generate_correlated_anomaly_data(
    n_normal: int = 1000,
    n_anomalies: int = 50,
    n_noise: int = 50,
    correlation: float = 0.98,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate multivariate correlated anomalies with identical N(0, 1) marginals on every column.

    Normal points satisfy x_1 ~ N(0, 1), x_2 = -rho * x_1 + sqrt(1 - rho^2) * eps (so x_1 + x_2 ~= 0).
    Anomalies satisfy x_1 ~ N(0, 1), x_2 = +rho * x_1 + sqrt(1 - rho^2) * eps (violating x_1 + x_2 ~= 0),
    filtered to lie away from the origin so they are genuine joint-constraint violations while
    preserving near-standard-normal marginals. Extra noise columns are i.i.d. N(0, 1).
    """
    if n_normal < 2 or n_anomalies < 1:
        raise ValueError("n_normal must be >= 2 and n_anomalies >= 1")
    if n_noise < 0:
        raise ValueError(f"n_noise must be non-negative, got {n_noise}")
    if not 0.0 < correlation < 1.0:
        raise ValueError(f"correlation must be in (0, 1), got {correlation}")

    rng = np.random.default_rng(seed)
    scale_orth = float(np.sqrt(1.0 - correlation**2))

    z_norm = rng.normal(0.0, 1.0, size=n_normal)
    e_norm = rng.normal(0.0, 1.0, size=n_normal)
    x1_norm = z_norm
    x2_norm = -correlation * z_norm + scale_orth * e_norm

    z_anom = rng.normal(0.0, 1.0, size=n_anomalies)
    e_anom = rng.normal(0.0, 1.0, size=n_anomalies)
    x1_anom = z_anom
    x2_anom = correlation * z_anom + scale_orth * e_anom

    signal = np.vstack(
        [
            np.column_stack([x1_norm, x2_norm]),
            np.column_stack([x1_anom, x2_anom]),
        ]
    )
    n_total = n_normal + n_anomalies
    if n_noise > 0:
        noise = rng.normal(0.0, 1.0, size=(n_total, n_noise))
        X = np.hstack([signal, noise]).astype(np.float64)
    else:
        X = signal.astype(np.float64)

    y = np.concatenate(
        [np.zeros(n_normal, dtype=np.int8), np.ones(n_anomalies, dtype=np.int8)]
    )
    return X, y


def _score_iforest(X: np.ndarray, trees: int, psi: int, seed: int) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    forest = train_iforest(X, num_trees=trees, subsample_size=psi, random_seed=seed)
    scores = iforest_scores(forest, X)
    return scores, time.perf_counter() - start


def _score_kurtosis_iforest(
    X: np.ndarray, subspace_size: int, trees: int, psi: int, seed: int
) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    model = train_kurtosis_iforest(
        X, subspace_size=subspace_size, num_trees=trees, subsample_size=psi, random_seed=seed
    )
    scores = evaluate_kurtosis_iforest(model, X)
    return scores, time.perf_counter() - start


def _score_lof(X: np.ndarray, lof_k: int) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    model = LocalOutlierFactor(n_neighbors=lof_k, n_jobs=1).fit(X)
    scores = -model.negative_outlier_factor_
    return scores, time.perf_counter() - start


def run_multidensity_experiment(
    density_ratios: list[float],
    contaminations: list[float],
    runs: int,
    seed: int,
    trees: int,
    psi: int,
    lof_k: int,
    data_seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Run Part A (Limitation 2) across the (density_ratio, contamination) grid."""
    raw_rows: list[dict] = []
    summary_rows: list[dict] = []

    for ratio in density_ratios:
        for contam in contaminations:
            X, y = generate_multidensity_data(
                density_ratio=ratio, contamination=contam, seed=data_seed
            )
            n, n_anom = X.shape[0], int(y.sum())

            # iForest (randomized, repeated `runs` times)
            if_aucs, if_recs, if_times = [], [], []
            for run in range(runs):
                run_seed = seed + run
                scores, elapsed = _score_iforest(X, trees=trees, psi=psi, seed=run_seed)
                auc = float(roc_auc_score(y, scores))
                rec = recall_at_k(y, scores)
                raw_rows.append(
                    {
                        "density_ratio": ratio,
                        "contamination": contam,
                        "method": "iforest",
                        "run": run,
                        "seed": run_seed,
                        "n": n,
                        "anomalies": n_anom,
                        "auc_roc": round(auc, 6),
                        "recall_at_k": round(rec, 6),
                        "total_s": round(elapsed, 6),
                    }
                )
                if_aucs.append(auc)
                if_recs.append(rec)
                if_times.append(elapsed)

            # LOF (deterministic, 1 run)
            lof_scores, lof_elapsed = _score_lof(X, lof_k=lof_k)
            lof_auc = float(roc_auc_score(y, lof_scores))
            lof_rec = recall_at_k(y, lof_scores)
            raw_rows.append(
                {
                    "density_ratio": ratio,
                    "contamination": contam,
                    "method": "lof",
                    "run": 0,
                    "seed": "",
                    "n": n,
                    "anomalies": n_anom,
                    "auc_roc": round(lof_auc, 6),
                    "recall_at_k": round(lof_rec, 6),
                    "total_s": round(lof_elapsed, 6),
                }
            )

            if_auc_mean = float(np.mean(if_aucs))
            if_auc_std = float(np.std(if_aucs, ddof=1)) if runs > 1 else 0.0
            if_rec_mean = float(np.mean(if_recs))
            if_rec_std = float(np.std(if_recs, ddof=1)) if runs > 1 else 0.0

            summary_rows.append(
                {
                    "density_ratio": ratio,
                    "contamination": contam,
                    "n": n,
                    "anomalies": n_anom,
                    "runs": runs,
                    "iforest_auc_mean": round(if_auc_mean, 4),
                    "iforest_auc_std": round(if_auc_std, 4),
                    "lof_auc": round(lof_auc, 4),
                    "auc_gap_lof_minus_iforest": round(lof_auc - if_auc_mean, 4),
                    "iforest_recall_mean": round(if_rec_mean, 4),
                    "iforest_recall_std": round(if_rec_std, 4),
                    "lof_recall": round(lof_rec, 4),
                    "recall_gap_lof_minus_iforest": round(lof_rec - if_rec_mean, 4),
                    "iforest_time_s": round(float(np.mean(if_times)), 4),
                    "lof_time_s": round(lof_elapsed, 4),
                }
            )
            print(
                f"  [Lim 2] ratio={ratio:>4.1f}, contam={contam:>4.0%}: "
                f"iForest AUC={if_auc_mean:.3f}±{if_auc_std:.3f} Rec@k={if_rec_mean:.3f} | "
                f"LOF AUC={lof_auc:.3f} Rec@k={lof_rec:.3f}"
            )

    return raw_rows, summary_rows


def run_noise_sweep_experiment(
    datasets: list[str],
    noise_dims: list[int],
    runs: int,
    seed: int,
    noise_seed: int,
    trees: int,
    psi: int,
) -> tuple[list[dict], list[dict]]:
    """Run Part B1 (Limitation 3): benchmark noise sweep comparing vanilla iForest vs. Kurtosis iForest."""
    raw_rows: list[dict] = []
    summary_rows: list[dict] = []

    for dataset in datasets:
        if not benchmark_path(dataset).exists():
            print(f"  [skip] {dataset}: benchmark not downloaded")
            continue
        X_clean, y = load_benchmark(dataset)
        n, d_orig = X_clean.shape

        for d_noise in noise_dims:
            X_aug = augment_with_noise(X_clean, n_noise=d_noise, noise_seed=noise_seed)
            d_total = X_aug.shape[1]

            for method in ("iforest", "iforest_kurtosis"):
                aucs, times = [], []
                for run in range(runs):
                    run_seed = seed + run
                    if method == "iforest":
                        scores, elapsed = _score_iforest(X_aug, trees=trees, psi=psi, seed=run_seed)
                    else:
                        scores, elapsed = _score_kurtosis_iforest(
                            X_aug, subspace_size=d_orig, trees=trees, psi=psi, seed=run_seed
                        )
                    auc = float(roc_auc_score(y, scores))
                    raw_rows.append(
                        {
                            "dataset": dataset,
                            "d_original": d_orig,
                            "d_noise": d_noise,
                            "d_total": d_total,
                            "method": method,
                            "run": run,
                            "seed": run_seed,
                            "n": n,
                            "auc_roc": round(auc, 6),
                            "total_s": round(elapsed, 6),
                        }
                    )
                    aucs.append(auc)
                    times.append(elapsed)

                auc_mean = float(np.mean(aucs))
                auc_std = float(np.std(aucs, ddof=1)) if runs > 1 else 0.0
                summary_rows.append(
                    {
                        "dataset": dataset,
                        "d_original": d_orig,
                        "d_noise": d_noise,
                        "d_total": d_total,
                        "method": method,
                        "runs": runs,
                        "n": n,
                        "auc_mean": round(auc_mean, 4),
                        "auc_std": round(auc_std, 4),
                        "time_mean_s": round(float(np.mean(times)), 4),
                    }
                )
            row_if = summary_rows[-2]
            row_ku = summary_rows[-1]
            print(
                f"  [Lim 3a] {dataset:<11} d_noise={d_noise:<3} (d={d_total:<3}): "
                f"iForest={row_if['auc_mean']:.3f}±{row_if['auc_std']:.3f} | "
                f"Kurtosis(k={d_orig})={row_ku['auc_mean']:.3f}±{row_ku['auc_std']:.3f}"
            )

    return raw_rows, summary_rows


def run_correlated_experiment(
    corr_noise_dims: list[int],
    runs: int,
    seed: int,
    trees: int,
    psi: int,
    lof_k: int,
    data_seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Run Part B2 (Limitation 3): multivariate correlated anomalies with identical N(0,1) marginals."""
    raw_rows: list[dict] = []
    summary_rows: list[dict] = []

    for d_noise in corr_noise_dims:
        X, y = generate_correlated_anomaly_data(n_noise=d_noise, seed=data_seed)
        n, d_total = X.shape

        for method in ("iforest", "iforest_kurtosis", "lof"):
            if method == "lof":
                scores, elapsed = _score_lof(X, lof_k=lof_k)
                auc = float(roc_auc_score(y, scores))
                rec = recall_at_k(y, scores)
                raw_rows.append(
                    {
                        "d_noise": d_noise,
                        "d_total": d_total,
                        "method": method,
                        "run": 0,
                        "seed": "",
                        "n": n,
                        "auc_roc": round(auc, 6),
                        "recall_at_k": round(rec, 6),
                        "total_s": round(elapsed, 6),
                    }
                )
                summary_rows.append(
                    {
                        "d_noise": d_noise,
                        "d_total": d_total,
                        "method": method,
                        "runs": 1,
                        "n": n,
                        "auc_mean": round(auc, 4),
                        "auc_std": 0.0,
                        "recall_mean": round(rec, 4),
                        "recall_std": 0.0,
                        "time_mean_s": round(elapsed, 4),
                    }
                )
            else:
                aucs, recs, times = [], [], []
                for run in range(runs):
                    run_seed = seed + run
                    if method == "iforest":
                        scores, elapsed = _score_iforest(X, trees=trees, psi=psi, seed=run_seed)
                    else:
                        scores, elapsed = _score_kurtosis_iforest(
                            X, subspace_size=2, trees=trees, psi=psi, seed=run_seed
                        )
                    auc = float(roc_auc_score(y, scores))
                    rec = recall_at_k(y, scores)
                    raw_rows.append(
                        {
                            "d_noise": d_noise,
                            "d_total": d_total,
                            "method": method,
                            "run": run,
                            "seed": run_seed,
                            "n": n,
                            "auc_roc": round(auc, 6),
                            "recall_at_k": round(rec, 6),
                            "total_s": round(elapsed, 6),
                        }
                    )
                    aucs.append(auc)
                    recs.append(rec)
                    times.append(elapsed)
                summary_rows.append(
                    {
                        "d_noise": d_noise,
                        "d_total": d_total,
                        "method": method,
                        "runs": runs,
                        "n": n,
                        "auc_mean": round(float(np.mean(aucs)), 4),
                        "auc_std": round(float(np.std(aucs, ddof=1)), 4) if runs > 1 else 0.0,
                        "recall_mean": round(float(np.mean(recs)), 4),
                        "recall_std": round(float(np.std(recs, ddof=1)), 4) if runs > 1 else 0.0,
                        "time_mean_s": round(float(np.mean(times)), 4),
                    }
                )
        r_if, r_ku, r_lof = summary_rows[-3], summary_rows[-2], summary_rows[-1]
        print(
            f"  [Lim 3b] correlated d_noise={d_noise:<3} (d={d_total:<3}): "
            f"iForest={r_if['auc_mean']:.3f}±{r_if['auc_std']:.3f} | "
            f"Kurtosis(k=2)={r_ku['auc_mean']:.3f}±{r_ku['auc_std']:.3f} | "
            f"LOF={r_lof['auc_mean']:.3f}"
        )

    return raw_rows, summary_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    path: Path,
    md_summary: list[dict],
    noise_summary: list[dict],
    corr_summary: list[dict],
    config: dict,
) -> None:
    lines = [
        "# Bonus Experiment 2: Empirical Evidence for Isolation Forest's Weaknesses",
        "",
        f"Generated on {config['started_at']} with `t={config['trees']}`, `psi={config['psi']}`, "
        f"`lof_k={config['lof_k']}`, and {config['runs']} run(s) for randomized methods "
        f"(seeds {config['seed']}..{config['seed'] + config['runs'] - 1}).",
        "",
        "## Part A (Limitation 2): Multi-Density Local Anomalies & Contamination Sweep",
        "",
        "| Density ratio | Contamination | n | Anomalies | iForest AUC-ROC | LOF AUC-ROC | Gap (LOF - iForest) | iForest Recall@k | LOF Recall@k |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in md_summary:
        lines.append(
            f"| {r['density_ratio']:.0f}x | {r['contamination']:.0%} | {r['n']} | {r['anomalies']} | "
            f"{r['iforest_auc_mean']:.3f} ± {r['iforest_auc_std']:.3f} | {r['lof_auc']:.3f} | "
            f"{r['auc_gap_lof_minus_iforest']:+.3f} | "
            f"{r['iforest_recall_mean']:.3f} ± {r['iforest_recall_std']:.3f} | {r['lof_recall']:.3f} |"
        )

    if noise_summary:
        lines += [
            "",
            "## Part B1 (Limitation 3): Benchmark Noise Sweep",
            "",
            "| Dataset | d_orig | d_noise | d_total | Vanilla iForest AUC | Kurtosis iForest (k=d_orig) AUC |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        pairs = list(dict.fromkeys((r["dataset"], r["d_noise"]) for r in noise_summary))
        for ds, dn in pairs:
            r_if = next(r for r in noise_summary if r["dataset"] == ds and r["d_noise"] == dn and r["method"] == "iforest")
            r_ku = next(r for r in noise_summary if r["dataset"] == ds and r["d_noise"] == dn and r["method"] == "iforest_kurtosis")
            ds_name = PAPER_DATASETS[ds]["name"] if ds in PAPER_DATASETS else ds
            lines.append(
                f"| {ds_name} | {r_if['d_original']} | {dn} | {r_if['d_total']} | "
                f"{r_if['auc_mean']:.4f} ± {r_if['auc_std']:.4f} | "
                f"{r_ku['auc_mean']:.4f} ± {r_ku['auc_std']:.4f} |"
            )

    if corr_summary:
        lines += [
            "",
            "## Part B2 (Limitation 3): Multivariate Correlated Anomalies (Identical N(0,1) Marginals)",
            "",
            "| d_noise | d_total | Vanilla iForest AUC | Kurtosis iForest (k=2) AUC | LOF AUC |",
            "|---:|---:|---:|---:|---:|",
        ]
        for dn in dict.fromkeys(r["d_noise"] for r in corr_summary):
            r_if = next(r for r in corr_summary if r["d_noise"] == dn and r["method"] == "iforest")
            r_ku = next(r for r in corr_summary if r["d_noise"] == dn and r["method"] == "iforest_kurtosis")
            r_lof = next(r for r in corr_summary if r["d_noise"] == dn and r["method"] == "lof")
            lines.append(
                f"| {dn} | {r_if['d_total']} | "
                f"{r_if['auc_mean']:.4f} ± {r_if['auc_std']:.4f} | "
                f"{r_ku['auc_mean']:.4f} ± {r_ku['auc_std']:.4f} | {r_lof['auc_mean']:.4f} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _apply_q1_style() -> None:
    """Configure Matplotlib to match Q1 CS journal standards (IEEE TPAMI / JMLR / NeurIPS)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.2,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def _save_q1_figure(fig, png_path: Path) -> None:
    """Save both 600-DPI PNG (for preview) and vector PDF (for LaTeX)."""
    fig.savefig(png_path, dpi=600)
    fig.savefig(png_path.with_suffix(".pdf"))


def plot_multidensity_scatter(
    path: Path, trees: int, psi: int, lof_k: int, seed: int, data_seed: int = 0
) -> None:
    """Q1-style visualization of Limitation 2 at sigma_2/sigma_1 = 10, contamination = 1%."""
    _apply_q1_style()
    import matplotlib.pyplot as plt

    X, y = generate_multidensity_data(density_ratio=10.0, contamination=0.01, seed=data_seed)
    k = int(y.sum())
    if_scores, _ = _score_iforest(X, trees=trees, psi=psi, seed=seed)
    lof_scores, _ = _score_lof(X, lof_k=lof_k)

    # Okabe-Ito colorblind-safe palette
    c_tn, c_fp, c_fn, c_tp = "#b8c2cc", "#E69F00", "#D55E00", "#009E73"
    panels = [
        (r"(a) iForest (global path length)", if_scores),
        (rf"(b) LOF (local density, $k={lof_k}$)", lof_scores),
    ]
    # Exact full text width of A4 with 2 cm margins (170 mm = 6.69 in)
    fig, axes = plt.subplots(1, 2, figsize=(6.69, 2.75), sharex=True, sharey=True)
    for ax, (title, scores) in zip(axes, panels):
        top_idx = np.zeros(len(y), dtype=bool)
        top_idx[np.argsort(scores)[::-1][:k]] = True
        tp = (y == 1) & top_idx
        fn = (y == 1) & (~top_idx)
        fp = (y == 0) & top_idx
        tn = (y == 0) & (~top_idx)

        ax.scatter(X[tn, 0], X[tn, 1], s=5, c=c_tn, alpha=0.55, linewidths=0, rasterized=True, label="Normal (TN)")
        ax.scatter(X[fp, 0], X[fp, 1], s=22, facecolors="none", edgecolors=c_fp, marker="s", linewidths=1.0, label="False alarm (FP)")
        ax.scatter(X[fn, 0], X[fn, 1], s=28, c=c_fn, marker="x", linewidths=1.1, label="Missed anomaly (FN)")
        ax.scatter(X[tp, 0], X[tp, 1], s=28, c=c_tp, marker="^", edgecolors="white", linewidths=0.3, label="Detected anomaly (TP)")

        auc = roc_auc_score(y, scores)
        rec = recall_at_k(y, scores, k=k)
        ax.set_title(title, pad=6)
        ax.text(
            0.03, 0.05,
            f"AUC-ROC = {auc:.3f}\nRecall@{k} = {rec:.2f}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", lw=0.6, alpha=0.92),
        )
        ax.set_xlabel(r"$x_1$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True)

    axes[0].set_ylabel(r"$x_2$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_q1_figure(fig, path)
    plt.close(fig)


def plot_multidensity_heatmap(
    path: Path, md_summary: list[dict], density_ratios: list[float], contaminations: list[float]
) -> None:
    """Q1-style 3x3 phase diagrams using perceptually uniform colorblind-safe YlGnBu colormap."""
    _apply_q1_style()
    import matplotlib.pyplot as plt

    lookup = {(r["density_ratio"], r["contamination"]): r for r in md_summary}
    auc_if = np.zeros((len(density_ratios), len(contaminations)))
    auc_lof = np.zeros_like(auc_if)
    rec_if = np.zeros_like(auc_if)
    rec_lof = np.zeros_like(auc_if)

    for i, ratio in enumerate(density_ratios):
        for j, contam in enumerate(contaminations):
            r = lookup[(ratio, contam)]
            auc_if[i, j] = r["iforest_auc_mean"]
            auc_lof[i, j] = r["lof_auc"]
            rec_if[i, j] = r["iforest_recall_mean"]
            rec_lof[i, j] = r["lof_recall"]

    fig, axes = plt.subplots(1, 2, figsize=(6.69, 2.65))
    panels = [
        (axes[0], auc_if, auc_lof, "(a) AUC-ROC (iForest vs. LOF)"),
        (axes[1], rec_if, rec_lof, r"(b) Recall@$k$ (iForest vs. LOF)"),
    ]
    for ax, mat_if, mat_lof, title in panels:
        im = ax.imshow(mat_if, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(contaminations)))
        ax.set_xticklabels([f"{c:.0%}" for c in contaminations])
        ax.set_yticks(range(len(density_ratios)))
        ax.set_yticklabels([rf"${r:.0f}\times$" for r in density_ratios])
        ax.set_xlabel("Contamination ratio")
        ax.set_ylabel(r"Density ratio ($\sigma_2 / \sigma_1$)")
        ax.set_title(title, pad=6)
        ax.tick_params(length=0)
        # Subtle white cell borders (clean journal matrix look)
        ax.set_xticks(np.arange(-0.5, len(contaminations), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(density_ratios), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", bottom=False, left=False)

        for i in range(len(density_ratios)):
            for j in range(len(contaminations)):
                val_if, val_lof = mat_if[i, j], mat_lof[i, j]
                txt_color = "white" if val_if >= 0.58 else "#1a1a1a"
                ax.text(
                    j, i, f"iF: {val_if:.2f}\nLOF: {val_lof:.2f}",
                    ha="center", va="center", fontsize=7.6, color=txt_color,
                    linespacing=1.25,
                )
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.04, aspect=16)
        cbar.ax.tick_params(labelsize=7.5, length=2)
        cbar.set_label("iForest score", fontsize=8.0)

    fig.tight_layout(w_pad=1.8)
    _save_q1_figure(fig, path)
    plt.close(fig)


def plot_highdim_and_correlation(
    path: Path, noise_summary: list[dict], corr_summary: list[dict]
) -> None:
    """Q1-style two-panel figure for Limitation 3 (Okabe-Ito palette, grayscale-safe line styles)."""
    _apply_q1_style()
    import matplotlib.pyplot as plt

    # Okabe-Ito colorblind-safe palette
    c_blue, c_orange, c_vermilion, c_green = "#0072B2", "#E69F00", "#D55E00", "#009E73"
    fig, axes = plt.subplots(1, 2, figsize=(6.69, 3.05), sharey=True)

    # Panel (a): Mammography & Satellite noise sweep
    ax = axes[0]
    styles = {
        ("mammography", "iforest"): (c_blue, "-", "o", "Mammography (Vanilla iF)"),
        ("mammography", "iforest_kurtosis"): (c_blue, "--", "s", "Mammography (Kurtosis iF)"),
        ("satellite", "iforest"): (c_vermilion, "-", "^", "Satellite (Vanilla iF)"),
        ("satellite", "iforest_kurtosis"): (c_vermilion, "--", "D", "Satellite (Kurtosis iF)"),
    }
    for (ds, method), (color, ls, marker, label) in styles.items():
        curve = sorted(
            [r for r in noise_summary if r["dataset"] == ds and r["method"] == method],
            key=lambda r: r["d_noise"],
        )
        if not curve:
            continue
        xs = [r["d_noise"] for r in curve]
        ys = np.array([r["auc_mean"] for r in curve])
        es = np.array([r["auc_std"] for r in curve])
        ax.plot(
            xs, ys, linestyle=ls, marker=marker, color=color, lw=1.35, ms=4.2,
            markerfacecolor="white" if ls == "--" else color, markeredgewidth=1.0, label=label,
        )
        ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.12, linewidths=0)
    ax.axhline(0.5, color="#666666", ls=":", lw=0.8)
    ax.set_xlabel("Added uniform $[0, 1]$ noise dimensions")
    ax.set_ylabel("AUC-ROC")
    ax.set_ylim(0.45, 0.96)
    ax.set_title("(a) Real benchmarks (univariate signal)", pad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True)
    ax.legend(
        fontsize=6.9, loc="upper center", bbox_to_anchor=(0.48, -0.23),
        ncol=2, columnspacing=0.9, handlelength=2.0, handletextpad=0.4,
    )

    # Panel (b): Multivariate correlated anomalies (N(0,1) marginals)
    ax = axes[1]
    corr_styles = {
        "iforest": (c_blue, "-", "o", "Vanilla iForest"),
        "iforest_kurtosis": (c_vermilion, "--", "s", r"Kurtosis iForest ($k=2$)"),
        "lof": (c_green, "-.", "^", r"LOF ($k=10$)"),
    }
    for method, (color, ls, marker, label) in corr_styles.items():
        curve = sorted(
            [r for r in corr_summary if r["method"] == method],
            key=lambda r: r["d_noise"],
        )
        if not curve:
            continue
        xs = [r["d_noise"] for r in curve]
        ys = np.array([r["auc_mean"] for r in curve])
        es = np.array([r["auc_std"] for r in curve])
        ax.plot(
            xs, ys, linestyle=ls, marker=marker, color=color, lw=1.35, ms=4.2,
            markerfacecolor="white" if ls == "--" else color, markeredgewidth=1.0, label=label,
        )
        if np.any(es > 0):
            ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.12, linewidths=0)
    ax.axhline(0.5, color="#666666", ls=":", lw=0.8)
    ax.set_xlabel(r"Added $\mathcal{N}(0, 1)$ noise dimensions")
    ax.set_title(r"(b) Correlated anomalies ($\mathcal{N}(0, 1)$ marginals)", pad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True)
    ax.legend(
        fontsize=6.9, loc="upper center", bbox_to_anchor=(0.5, -0.23),
        ncol=2, columnspacing=1.0, handlelength=2.0, handletextpad=0.4,
    )

    fig.tight_layout(w_pad=1.4)
    _save_q1_figure(fig, path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Bonus Experiment 2: Empirical verification of Isolation Forest weaknesses (Limitations 2 & 3)."
    )
    parser.add_argument("--runs", type=int, default=10, help="repetitions for randomized methods (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="starting seed for randomized methods (default: 42)")
    parser.add_argument("--data-seed", type=int, default=0, help="seed for synthetic data generation (default: 0)")
    parser.add_argument("--noise-seed", type=int, default=12345, help="seed for benchmark noise augmentation (default: 12345)")
    parser.add_argument("--trees", type=int, default=100, help="number of trees t (default: 100)")
    parser.add_argument("--psi", type=int, default=256, help="sub-sampling size psi (default: 256)")
    parser.add_argument("--lof-k", type=int, default=10, help="neighbors k for LOF (default: 10)")
    parser.add_argument("--density-ratios", nargs="+", type=float, default=DEFAULT_DENSITY_RATIOS)
    parser.add_argument("--contaminations", nargs="+", type=float, default=DEFAULT_CONTAMINATIONS)
    parser.add_argument("--datasets", nargs="+", choices=list(PAPER_DATASETS), default=DEFAULT_NOISE_BENCHMARKS)
    parser.add_argument("--noise-dims", nargs="+", type=int, default=DEFAULT_NOISE_DIMS)
    parser.add_argument("--corr-noise-dims", nargs="+", type=int, default=DEFAULT_CORR_NOISE_DIMS)
    parser.add_argument("--no-plot", action="store_true", help="skip generating PNG/PDF figures")
    parser.add_argument("--plot-only", action="store_true", help="regenerate figures from existing summary CSVs")
    parser.add_argument("--output-prefix", default="weakness_evidence", help="prefix of output files")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="directory for output artifacts")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / args.output_prefix

    if args.plot_only:
        def _read_csv_typed(path: Path, float_cols: set[str], int_cols: set[str]) -> list[dict]:
            with path.open("r", encoding="utf-8") as handle:
                rows_out = []
                for r in csv.DictReader(handle):
                    for col in float_cols:
                        if col in r and r[col] != "":
                            r[col] = float(r[col])
                    for col in int_cols:
                        if col in r and r[col] != "":
                            r[col] = int(r[col])
                    rows_out.append(r)
                return rows_out

        md_summary = _read_csv_typed(
            Path(f"{prefix}_multidensity_summary.csv"),
            {"density_ratio", "contamination", "iforest_auc_mean", "iforest_auc_std", "lof_auc",
             "iforest_recall_mean", "iforest_recall_std", "lof_recall"},
            {"n", "anomalies", "runs"},
        )
        noise_summary = _read_csv_typed(
            Path(f"{prefix}_noise_summary.csv"),
            {"auc_mean", "auc_std", "time_mean_s"},
            {"d_original", "d_noise", "d_total", "runs", "n"},
        )
        corr_summary = _read_csv_typed(
            Path(f"{prefix}_correlated_summary.csv"),
            {"auc_mean", "auc_std", "recall_mean", "recall_std", "time_mean_s"},
            {"d_noise", "d_total", "runs", "n"},
        )
    else:
        config = {
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        }

        print("=== Part A (Limitation 2): Multi-Density Local Anomalies & Contamination Sweep ===")
        md_runs, md_summary = run_multidensity_experiment(
            density_ratios=args.density_ratios,
            contaminations=args.contaminations,
            runs=args.runs,
            seed=args.seed,
            trees=args.trees,
            psi=args.psi,
            lof_k=args.lof_k,
            data_seed=args.data_seed,
        )
        write_csv(Path(f"{prefix}_multidensity_runs.csv"), md_runs)
        write_csv(Path(f"{prefix}_multidensity_summary.csv"), md_summary)

        print("\n=== Part B1 (Limitation 3): Benchmark Noise Sweep ===")
        noise_runs, noise_summary = run_noise_sweep_experiment(
            datasets=args.datasets,
            noise_dims=args.noise_dims,
            runs=args.runs,
            seed=args.seed,
            noise_seed=args.noise_seed,
            trees=args.trees,
            psi=args.psi,
        )
        write_csv(Path(f"{prefix}_noise_runs.csv"), noise_runs)
        write_csv(Path(f"{prefix}_noise_summary.csv"), noise_summary)

        print("\n=== Part B2 (Limitation 3): Multivariate Correlated Anomalies ===")
        corr_runs, corr_summary = run_correlated_experiment(
            corr_noise_dims=args.corr_noise_dims,
            runs=args.runs,
            seed=args.seed,
            trees=args.trees,
            psi=args.psi,
            lof_k=args.lof_k,
            data_seed=args.data_seed,
        )
        write_csv(Path(f"{prefix}_correlated_runs.csv"), corr_runs)
        write_csv(Path(f"{prefix}_correlated_summary.csv"), corr_summary)

        config["finished_at"] = datetime.now().isoformat(timespec="seconds")
        write_markdown(Path(f"{prefix}_summary.md"), md_summary, noise_summary, corr_summary, config)
        Path(f"{prefix}_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    if not args.no_plot:
        plot_multidensity_scatter(
            out_dir / "weakness_multidensity_scatter.png",
            trees=args.trees,
            psi=args.psi,
            lof_k=args.lof_k,
            seed=args.seed,
            data_seed=args.data_seed,
        )
        plot_multidensity_heatmap(
            out_dir / "weakness_multidensity_heatmap.png",
            md_summary=md_summary,
            density_ratios=args.density_ratios,
            contaminations=args.contaminations,
        )
        plot_highdim_and_correlation(
            out_dir / "weakness_highdim_correlation.png",
            noise_summary=noise_summary,
            corr_summary=corr_summary,
        )

    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
