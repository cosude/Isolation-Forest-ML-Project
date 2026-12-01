"""
Unit and integration tests for src/experiments/high_dim_analysis.py.

Run from repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.algorithms import anomaly_score, average_path_length
from src.experiments import high_dim_analysis as hda
from src.structures import ExternalNode, InternalNode, Node


def _manual_local_path_length(x_sub: np.ndarray, node: Node, selected: np.ndarray, depth: int = 0) -> float:
    """Traverse a remapped tree using local indices on a sliced X[:, selected] vector."""
    if isinstance(node, ExternalNode):
        return depth + average_path_length(node.size)
    assert isinstance(node, InternalNode)
    local_idx = int(np.flatnonzero(selected == node.split_att)[0])
    if x_sub[local_idx] < node.split_value:
        return _manual_local_path_length(x_sub, node.left, selected, depth + 1)
    return _manual_local_path_length(x_sub, node.right, selected, depth + 1)


def _collect_split_attributes(node: Node) -> set[int]:
    if isinstance(node, ExternalNode):
        return set()
    assert isinstance(node, InternalNode)
    return {node.split_att} | _collect_split_attributes(node.left) | _collect_split_attributes(node.right)


def test_augment_with_noise_preserves_original_and_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(loc=5.0, scale=2.0, size=(40, 6))

    noisy_a = hda.augment_with_noise(X, n_noise=50, noise_seed=999)
    noisy_b = hda.augment_with_noise(X, n_noise=50, noise_seed=999)
    noisy_c = hda.augment_with_noise(X, n_noise=50, noise_seed=1000)

    assert noisy_a.shape == (40, 56)
    assert np.array_equal(noisy_a[:, :6], X)
    assert np.all((noisy_a[:, 6:] >= 0.0) & (noisy_a[:, 6:] <= 1.0))
    assert np.array_equal(noisy_a, noisy_b)
    assert not np.array_equal(noisy_a[:, 6:], noisy_c[:, 6:])

    zero_noise = hda.augment_with_noise(X, n_noise=0, noise_seed=999)
    assert zero_noise.shape == X.shape
    assert np.array_equal(zero_noise, X)
    assert zero_noise is not X

    with pytest.raises(ValueError, match="non-negative"):
        hda.augment_with_noise(X, n_noise=-1)


def test_compute_kurtosis_handles_outliers_uniform_and_zero_variance() -> None:
    rng = np.random.default_rng(7)
    n = 256
    # Column 0: concentrated normal cluster with a few distant outliers (high Kurtosis).
    col_outlier = rng.normal(0.0, 0.1, size=n)
    col_outlier[:4] = 20.0
    # Column 1: uniform [0, 1] noise (negative excess Kurtosis around -1.2).
    col_uniform = rng.uniform(0.0, 1.0, size=n)
    # Column 2 & 3: zero-variance constant columns (including non-trivial float value).
    col_const_zero = np.zeros(n, dtype=np.float64)
    col_const_float = np.full(n, 3.141592653589793, dtype=np.float64)

    X_sub = np.column_stack([col_outlier, col_uniform, col_const_zero, col_const_float])
    kurt = hda.compute_kurtosis(X_sub)

    assert kurt.shape == (4,)
    assert np.all(np.isfinite(kurt))
    assert kurt[0] > kurt[1]
    assert kurt[2] < kurt[1]
    assert kurt[3] < kurt[1]
    assert kurt[2] == kurt[3]

    # Edge cases: all-constant matrix and 1-row matrix must produce finite outputs without NaN.
    all_const = np.full((20, 5), 7.5, dtype=np.float64)
    kurt_const = hda.compute_kurtosis(all_const)
    assert np.all(np.isfinite(kurt_const))

    single_row = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    kurt_single = hda.compute_kurtosis(single_row)
    assert np.all(np.isfinite(kurt_single))


def test_select_top_k_kurtosis_deterministic_ties_and_validation() -> None:
    # Two pairs of identical columns guarantee exact Kurtosis ties.
    base_a = np.linspace(0.0, 1.0, 32)
    base_b = np.concatenate([np.zeros(30), np.array([10.0, 10.0])])
    X_ties = np.column_stack([base_a, base_a.copy(), base_b, base_b.copy()])

    sel_1 = hda.select_top_k_kurtosis(X_ties, k=3, rng=np.random.default_rng(123))
    sel_2 = hda.select_top_k_kurtosis(X_ties, k=3, rng=np.random.default_rng(123))
    assert np.array_equal(sel_1, sel_2)
    # High-kurtosis tied pair (indices 2 and 3) must rank ahead of uniform-like pair (0 and 1).
    assert set(sel_1[:2]) == {2, 3}

    with pytest.raises(ValueError, match="subspace_size"):
        hda.select_top_k_kurtosis(X_ties, k=0, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="subspace_size"):
        hda.select_top_k_kurtosis(X_ties, k=5, rng=np.random.default_rng(0))


def test_kurtosis_iforest_subspace_training_and_scoring_consistency() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(300, 12))
    X[:10, [2, 7, 10]] += 12.0

    k = 3
    model = hda.train_kurtosis_iforest(
        X, subspace_size=k, num_trees=15, subsample_size=64, random_seed=42
    )

    assert len(model.forest.trees) == 15
    assert len(model.selected_attributes) == 15
    for tree, selected in zip(model.forest.trees, model.selected_attributes):
        assert selected.shape == (k,)
        assert len(set(selected.tolist())) == k
        split_atts = _collect_split_attributes(tree.root)
        assert split_atts.issubset(set(selected.tolist()))

    fast_scores = hda.evaluate_kurtosis_iforest(model, X)
    manual_scores = np.empty(X.shape[0], dtype=np.float64)
    for idx in range(X.shape[0]):
        total_h = 0.0
        for tree, selected in zip(model.forest.trees, model.selected_attributes):
            total_h += _manual_local_path_length(X[idx, selected], tree.root, selected)
        avg_h = total_h / len(model.forest.trees)
        manual_scores[idx] = anomaly_score(avg_h, model.forest.subsample_size)

    assert np.allclose(fast_scores, manual_scores, rtol=0.0, atol=1e-12)


def test_kurtosis_iforest_psi_clamping_and_reproducibility() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(25, 10))

    model_a = hda.train_kurtosis_iforest(
        X, subspace_size=4, num_trees=20, subsample_size=256, random_seed=77
    )
    model_b = hda.train_kurtosis_iforest(
        X, subspace_size=4, num_trees=20, subsample_size=256, random_seed=77
    )
    model_c = hda.train_kurtosis_iforest(
        X, subspace_size=4, num_trees=20, subsample_size=256, random_seed=78
    )

    assert model_a.forest.subsample_size == 25
    for sel_a, sel_b in zip(model_a.selected_attributes, model_b.selected_attributes):
        assert np.array_equal(sel_a, sel_b)

    scores_a = hda.evaluate_kurtosis_iforest(model_a, X)
    scores_b = hda.evaluate_kurtosis_iforest(model_b, X)
    scores_c = hda.evaluate_kurtosis_iforest(model_c, X)

    assert np.array_equal(scores_a, scores_b)
    assert not np.array_equal(scores_a, scores_c)

    with pytest.raises(ValueError, match="subspace_size"):
        hda.train_kurtosis_iforest(X, subspace_size=0)
    with pytest.raises(ValueError, match="subspace_size"):
        hda.train_kurtosis_iforest(X, subspace_size=11)


def test_kurtosis_iforest_improves_over_unreduced_on_noisy_synthetic() -> None:
    rng = np.random.default_rng(2026)
    n_normal, n_anom = 600, 24
    X_norm = rng.normal(0.0, 0.5, size=(n_normal, 4))
    X_anom = rng.uniform(5.0, 8.0, size=(n_anom, 4))
    X_clean = np.vstack([X_norm, X_anom])
    y = np.array([0] * n_normal + [1] * n_anom, dtype=np.int8)

    X_noisy = hda.augment_with_noise(X_clean, n_noise=100, noise_seed=321)

    model_k4 = hda.train_kurtosis_iforest(
        X_noisy, subspace_size=4, num_trees=50, subsample_size=256, random_seed=42
    )
    model_full = hda.train_kurtosis_iforest(
        X_noisy, subspace_size=104, num_trees=50, subsample_size=256, random_seed=42
    )

    auc_k4 = float(roc_auc_score(y, hda.evaluate_kurtosis_iforest(model_k4, X_noisy)))
    auc_full = float(roc_auc_score(y, hda.evaluate_kurtosis_iforest(model_full, X_noisy)))

    assert auc_k4 > 0.95
    assert auc_k4 > auc_full + 0.10


def test_cli_end_to_end_scoped_run_and_missing_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(99)
    X_norm = rng.normal(0.0, 0.5, size=(240, 6))
    X_anom = rng.uniform(5.0, 8.0, size=(12, 6))
    X_syn = np.vstack([X_norm, X_anom])
    y_syn = np.array([0] * 240 + [1] * 12, dtype=np.int8)

    fake_path = tmp_path / "mammography.npz"
    fake_path.write_bytes(b"placeholder")

    monkeypatch.setattr(hda, "benchmark_path", lambda key: fake_path if key == "mammography" else tmp_path / f"{key}.npz")
    monkeypatch.setattr(hda, "load_benchmark", lambda key: (X_syn.copy(), y_syn.copy()))

    hda.main(
        [
            "--datasets",
            "mammography",
            "--subspace-sizes",
            "2",
            "6",
            "26",
            "--noise-dims",
            "20",
            "--runs",
            "2",
            "--trees",
            "20",
            "--psi",
            "64",
            "--output-prefix",
            "test_hd",
            "--output-dir",
            str(tmp_path),
        ]
    )

    runs_csv = tmp_path / "test_hd_runs.csv"
    summary_csv = tmp_path / "test_hd_summary.csv"
    summary_md = tmp_path / "test_hd_summary.md"
    config_json = tmp_path / "test_hd_config.json"

    for artifact in (runs_csv, summary_csv, summary_md, config_json):
        assert artifact.exists()

    with runs_csv.open("r", encoding="utf-8") as handle:
        run_rows = list(csv.DictReader(handle))
    # 2 runs for clean + 2*3 runs for kurtosis (k=2,6,26) + 1 run for knn = 9 rows
    assert len(run_rows) == 9
    for row in run_rows:
        auc_val = float(row["auc"])
        assert not math.isnan(auc_val)
        assert 0.0 <= auc_val <= 1.0

    with summary_csv.open("r", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 5
    clean_row = next(r for r in summary_rows if r["method"] == "iforest_clean")
    assert float(clean_row["auc_diff_vs_clean"]) == 0.0

    k6_row = next(r for r in summary_rows if r["method"] == "iforest_kurtosis" and r["subspace_size"] == "6")
    expected_diff = round(float(k6_row["auc_mean"]) - float(clean_row["auc_mean"]), 4)
    assert math.isclose(float(k6_row["auc_diff_vs_clean"]), expected_diff, abs_tol=1e-4)

    config = json.loads(config_json.read_text(encoding="utf-8"))
    assert config["datasets_used"]["mammography"]["d_total"] == 26
    assert "AUC Comparison" in summary_md.read_text(encoding="utf-8")

    # Missing dataset should raise an actionable FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="download_datasets"):
        hda.main(
            [
                "--datasets",
                "annthyroid",
                "--output-prefix",
                "missing_hd",
                "--output-dir",
                str(tmp_path),
            ]
        )
