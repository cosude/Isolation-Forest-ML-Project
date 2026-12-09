from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.algorithms import evaluate_eif, train_eif, train_iforest
from src.experiments.common import iforest_scores
from src.experiments.eif_comparison import scale_features
from src.experiments.synthetic_data import ring, two_blobs
from src.structures import ExternalNode, HyperplaneNode


def _walk(node, depth=0):
    yield node, depth
    if isinstance(node, HyperplaneNode):
        yield from _walk(node.left, depth + 1)
        yield from _walk(node.right, depth + 1)


def test_tree_respects_height_limit_and_node_count() -> None:
    X = np.random.default_rng(0).normal(size=(500, 4))
    psi = 64
    forest = train_eif(X, num_trees=10, subsample_size=psi, random_seed=1)
    assert forest.height_limit == math.ceil(math.log2(psi))
    for tree in forest.trees:
        nodes = list(_walk(tree.root))
        assert max(depth for _, depth in nodes) <= forest.height_limit
        assert len(nodes) <= 2 * psi - 1
        # tổng số điểm ở các lá bằng kích thước mẫu con
        assert sum(node.size for node, _ in nodes if isinstance(node, ExternalNode)) == psi


def test_extension_level_sets_number_of_slope_components() -> None:
    X = np.random.default_rng(0).normal(size=(300, 5))
    for level in (0, 2, 4):
        forest = train_eif(X, num_trees=5, subsample_size=128, extension_level=level, random_seed=0)
        for tree in forest.trees:
            for node, _ in _walk(tree.root):
                if isinstance(node, HyperplaneNode):
                    assert node.coords.size == level + 1


def test_default_extension_is_full_and_invalid_level_rejected() -> None:
    X = np.random.default_rng(0).normal(size=(100, 3))
    assert train_eif(X, num_trees=2, random_seed=0).extension_level == 2
    with pytest.raises(ValueError):
        train_eif(X, extension_level=3)
    with pytest.raises(ValueError):
        train_eif(X[:, 0])


def test_scores_are_bounded_and_reproducible() -> None:
    X, _ = two_blobs()
    a = evaluate_eif(train_eif(X, num_trees=20, random_seed=7), X)
    b = evaluate_eif(train_eif(X, num_trees=20, random_seed=7), X)
    assert np.array_equal(a, b)
    assert np.all((a > 0) & (a <= 1))


def test_extension_zero_matches_iforest_on_average() -> None:
    # e = 0 là cách cắt song song trục, nên điểm trung bình phải gần như iForest
    X, _ = ring()
    eif0 = np.mean([evaluate_eif(train_eif(X, 100, 256, 0, s), X) for s in range(5)], axis=0)
    iso = np.mean([iforest_scores(train_iforest(X, 100, 256, s), X) for s in range(5)], axis=0)
    assert np.abs(eif0 - iso).mean() < 0.01


def test_full_extension_beats_axis_parallel_on_ring() -> None:
    X, y = ring()
    auc_iso = roc_auc_score(y, iforest_scores(train_iforest(X, 100, 256, 42), X))
    auc_eif = roc_auc_score(y, evaluate_eif(train_eif(X, 100, 256, None, 42), X))
    assert auc_eif > auc_iso


def test_scale_features_and_iforest_scale_invariance() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3)) * np.array([1.0, 100.0, 0.01])
    Z = scale_features(X, "zscore")
    assert np.allclose(Z.mean(axis=0), 0.0) and np.allclose(Z.std(axis=0), 1.0)
    # iForest chỉ dùng ngưỡng đều trong [min, max] nên đổi thang đo không làm đổi điểm
    a = iforest_scores(train_iforest(X, 50, 128, 3), X)
    b = iforest_scores(train_iforest(Z, 50, 128, 3), Z)
    assert np.allclose(a, b)
    constant = np.column_stack([np.ones(10), np.arange(10.0)])
    assert np.all(np.isfinite(scale_features(constant, "zscore")))
    assert np.all(np.isfinite(scale_features(constant, "minmax")))
