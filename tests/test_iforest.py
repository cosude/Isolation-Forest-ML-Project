from __future__ import annotations
import math
import numpy as np

from src.structures import ExternalNode, InternalNode, Node
from src.algorithms import (
    anomaly_score,
    average_path_length,
    evaluate_iforest,
    top_anomalies,
    train_iforest,
)


def _count_nodes(node: Node) -> int:
    if isinstance(node, ExternalNode):
        return 1
    return 1 + _count_nodes(node.left) + _count_nodes(node.right)


def _max_depth(node: Node, depth: int = 0) -> int:
    if isinstance(node, ExternalNode):
        return depth
    return max(_max_depth(node.left, depth + 1), _max_depth(node.right, depth + 1))


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via pairwise comparison (handles ties)."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    comparisons = (pos[:, None] > neg[None, :]).astype(np.float64)
    ties = (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(np.mean(comparisons + 0.5 * ties))


def test_average_path_length_base_cases() -> None:
    assert average_path_length(0) == 0.0
    assert average_path_length(1) == 0.0
    assert average_path_length(2) == 1.0
    assert average_path_length(256) > average_path_length(128) > 1.0


def test_anomaly_score_properties() -> None:
    psi = 256
    c_psi = average_path_length(psi)

    # E(h(x)) -> 0 implies s -> 1; E(h(x)) == c(psi) implies s == 0.5
    assert math.isclose(anomaly_score(0.0, psi), 1.0, rel_tol=1e-9)
    assert math.isclose(anomaly_score(c_psi, psi), 0.5, rel_tol=1e-9)

    # Monotonicity: shorter path lengths produce strictly higher anomaly scores
    assert anomaly_score(2.0, psi) > anomaly_score(c_psi, psi) > anomaly_score(20.0, psi)


def test_tree_structural_bounds() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    psi = 64
    expected_limit = math.ceil(math.log2(psi))

    forest = train_iforest(X, num_trees=20, subsample_size=psi, random_seed=42)

    assert len(forest.trees) == 20
    assert forest.height_limit == expected_limit

    for tree in forest.trees:
        # Proper binary tree built on psi points has at most 2*psi - 1 nodes
        assert _count_nodes(tree.root) <= 2 * psi - 1
        assert _max_depth(tree.root) <= expected_limit


def test_identical_points_stopping_condition() -> None:
    # All points identical -> every tree must stop immediately at the root
    X = np.ones((50, 3), dtype=np.float64)
    forest = train_iforest(X, num_trees=10, subsample_size=32, random_seed=7)

    for tree in forest.trees:
        assert isinstance(tree.root, ExternalNode)
        assert tree.root.size == 32

    scores = evaluate_iforest(forest, X)
    # Every point has h(x) = 0 + c(32), so s(x, 32) == 0.5
    assert np.allclose(scores, 0.5)


def test_dataset_smaller_than_subsample_size() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(15, 2))
    forest = train_iforest(X, num_trees=10, subsample_size=256, random_seed=123)

    assert forest.subsample_size == 15
    scores = evaluate_iforest(forest, X)
    assert scores.shape == (15,)
    assert np.all((scores > 0.0) & (scores <= 1.0))


def test_reproducibility() -> None:
    rng = np.random.default_rng(99)
    X = rng.normal(size=(300, 5))

    forest_a = train_iforest(X, num_trees=50, subsample_size=128, random_seed=42)
    forest_b = train_iforest(X, num_trees=50, subsample_size=128, random_seed=42)
    forest_c = train_iforest(X, num_trees=50, subsample_size=128, random_seed=43)

    scores_a = evaluate_iforest(forest_a, X)
    scores_b = evaluate_iforest(forest_b, X)
    scores_c = evaluate_iforest(forest_c, X)

    assert np.array_equal(scores_a, scores_b)
    assert not np.array_equal(scores_a, scores_c)


def test_synthetic_anomaly_detection() -> None:
    rng = np.random.default_rng(2026)

    # Normal cluster centered at origin + distant outliers
    n_normal = 480
    n_anomalies = 20
    X_normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, 2))
    X_anomalies = rng.uniform(low=6.0, high=10.0, size=(n_anomalies, 2))

    X = np.vstack([X_normal, X_anomalies])
    y_true = np.array([0] * n_normal + [1] * n_anomalies)

    forest = train_iforest(X, num_trees=100, subsample_size=256, random_seed=42)
    scores = evaluate_iforest(forest, X)

    # Score bounds: 0 < s <= 1
    assert np.all((scores > 0.0) & (scores <= 1.0))

    # Anomalies should be clearly separated from normal instances
    auc = _roc_auc_score(y_true, scores)
    assert auc > 0.98, f"Expected AUC > 0.98, got {auc:.4f}"

    # Top m retrieved indices should be almost entirely true anomalies
    top_idx = top_anomalies(scores, m=n_anomalies)
    precision_at_m = float(np.mean(y_true[top_idx] == 1))
    assert precision_at_m >= 0.9, f"Expected precision@m >= 0.9, got {precision_at_m:.2f}"


if __name__ == "__main__":
    tests = [
        test_average_path_length_base_cases,
        test_anomaly_score_properties,
        test_tree_structural_bounds,
        test_identical_points_stopping_condition,
        test_dataset_smaller_than_subsample_size,
        test_reproducibility,
        test_synthetic_anomaly_detection,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")