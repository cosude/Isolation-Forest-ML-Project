"""Unit tests for Bonus Experiment 2 (src/experiments/weakness_evidence.py)."""
from __future__ import annotations

import numpy as np
import pytest

from src.experiments.high_dim_analysis import compute_kurtosis
from src.experiments.weakness_evidence import (
    generate_correlated_anomaly_data,
    generate_multidensity_data,
    main,
    recall_at_k,
)


def test_recall_at_k_exact_and_partial():
    y = np.array([0, 0, 1, 0, 1], dtype=np.int8)
    perfect = np.array([0.1, 0.2, 0.9, 0.3, 0.8])
    partial = np.array([0.95, 0.2, 0.9, 0.3, 0.1])
    assert recall_at_k(y, perfect) == pytest.approx(1.0)
    assert recall_at_k(y, partial) == pytest.approx(0.5)


def test_recall_at_k_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        recall_at_k(np.zeros(5, dtype=np.int8), np.arange(5, dtype=float))
    with pytest.raises(ValueError):
        recall_at_k(np.array([0, 1]), np.array([0.1, 0.9]), k=0)


def test_generate_multidensity_data_properties_and_determinism():
    X1, y1 = generate_multidensity_data(density_ratio=10.0, contamination=0.10, seed=7)
    X2, y2 = generate_multidensity_data(density_ratio=10.0, contamination=0.10, seed=7)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)
    assert X1.ndim == 2 and X1.shape[1] == 2
    assert set(np.unique(y1)) == {0, 1}
    assert y1.mean() == pytest.approx(0.10, abs=0.01)


def test_generate_correlated_data_has_standard_normal_marginals():
    X, y = generate_correlated_anomaly_data(
        n_normal=2000, n_anomalies=100, n_noise=20, correlation=0.98, seed=0
    )
    assert X.shape == (2100, 22)
    assert int(y.sum()) == 100
    # Every marginal (signal and noise) follows N(0, 1), so excess kurtosis is near 0.
    kurt = compute_kurtosis(X)
    assert np.all(np.abs(kurt) < 0.6)
    # Normal points satisfy x1 + x2 ~= 0; anomalies violate it strongly.
    normal_sum_std = np.std(X[y == 0, 0] + X[y == 0, 1])
    anom_sum_std = np.std(X[y == 1, 0] + X[y == 1, 1])
    assert anom_sum_std > 5.0 * normal_sum_std


def test_weakness_evidence_cli_smoke(tmp_path):
    main(
        [
            "--runs", "2",
            "--trees", "20",
            "--psi", "64",
            "--density-ratios", "2", "10",
            "--contaminations", "0.01", "0.10",
            "--datasets", "mammography",
            "--noise-dims", "0", "20",
            "--corr-noise-dims", "0", "10",
            "--output-dir", str(tmp_path),
            "--output-prefix", "smoke",
        ]
    )
    for name in [
        "smoke_multidensity_runs.csv",
        "smoke_multidensity_summary.csv",
        "smoke_noise_runs.csv",
        "smoke_noise_summary.csv",
        "smoke_correlated_runs.csv",
        "smoke_correlated_summary.csv",
        "smoke_summary.md",
        "smoke_config.json",
        "weakness_multidensity_scatter.png",
        "weakness_multidensity_heatmap.png",
        "weakness_highdim_correlation.png",
    ]:
        assert (tmp_path / name).is_file(), f"Missing output: {name}"
