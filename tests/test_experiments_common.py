"""
Kiểm thử các hàm trong src/experiments/common.py.

Cách chạy (từ thư mục gốc của repo)::
    python -m pytest -q tests
"""
from __future__ import annotations

import numpy as np

from src.algorithms import evaluate_iforest, train_iforest
from src.experiments.common import iforest_scores, stratified_subsample


# iforest_scores phải cho cùng kết quả với evaluate_iforest của nhóm
def test_batch_scores_match_reference_evaluation() -> None:
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(size=(600, 5)), rng.normal(loc=6.0, size=(20, 5))])  # 600 bình thường, 20 bất thường
    X = np.vstack([X, X[:30]])  # thêm hàng trùng để có lá chứa nhiều điểm giống nhau
    forest = train_iforest(X, num_trees=50, subsample_size=128, random_seed=3)

    fast = iforest_scores(forest, X)
    reference = evaluate_iforest(forest, X)

    assert np.allclose(fast, reference, rtol=0.0, atol=1e-12)  # chỉ lệch ở chữ số cuối do làm tròn
    assert np.array_equal(np.argsort(fast, kind="stable"), np.argsort(reference, kind="stable"))  # cùng thứ hạng nên cùng AUC


# Mẫu con lấy từ dữ liệu có 5% bất thường cũng phải có 5% bất thường
def test_stratified_subsample_keeps_anomaly_ratio() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10_000, 3))
    y = np.zeros(10_000, dtype=np.int8)
    y[:500] = 1

    X_sub, y_sub = stratified_subsample(X, y, 1_000, np.random.default_rng(1))

    assert X_sub.shape == (1_000, 3)
    assert y_sub.sum() == 50
