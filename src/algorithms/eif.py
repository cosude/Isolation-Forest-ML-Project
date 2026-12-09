"""Extended Isolation Forest (Hariri, Carrasco Kind và Brunner, 2019).

Khác iForest duy nhất ở cách chia tại mỗi nút trong: thay vì chọn một thuộc tính q
và ngưỡng p (x_q < p), EIF chọn một siêu phẳng có hướng ngẫu nhiên:
    * vector pháp tuyến n, mỗi thành phần lấy từ N(0, 1);
    * điểm chặn p, mỗi thành phần lấy đều trong [min, max] của dữ liệu tại nút;
    * điểm x sang trái khi (x - p) . n < 0.
Mức mở rộng e (extension level) quy định n có e + 1 thành phần khác 0:
e = 0 cho lại cách cắt song song trục của iForest, e = d - 1 là siêu phẳng tự do.
Độ dài đường đi, c(n) và điểm bất thường s = 2^(-E(h(x)) / c(psi)) giữ nguyên như iForest.

Một chi tiết cài đặt khác mã gốc của EIF: các thành phần khác 0 của n chỉ được chọn
trong các thuộc tính còn thay đổi tại nút (min < max), giống itree.py của nhóm.
Nhờ vậy khi e = 0, EIF có cùng phân phối cách cắt với iForest của nhóm.
"""
from __future__ import annotations

import numpy as np

from src.structures import (
    ExtendedIsolationForest,
    ExtendedNode,
    ExternalNode,
    HyperplaneNode,
    IsolationTree,
)
from .scoring import average_path_length


def _build_node(
    X: np.ndarray,
    current_height: int,
    height_limit: int,
    extension_level: int,
    rng: np.random.Generator,
) -> ExtendedNode:
    n_samples = X.shape[0]
    if current_height >= height_limit or n_samples <= 1:
        return ExternalNode(size=n_samples)

    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    valid_attributes = np.flatnonzero(mins < maxs)
    if valid_attributes.size == 0:  # mọi điểm trùng nhau, không chia được nữa
        return ExternalNode(size=n_samples)

    # e + 1 thành phần khác 0 của n, chọn trong các thuộc tính còn thay đổi
    k = min(extension_level + 1, valid_attributes.size)
    coords = np.sort(rng.choice(valid_attributes, size=k, replace=False))
    weights = rng.normal(size=k)  # hướng ngẫu nhiên của siêu phẳng
    intercept = rng.uniform(mins[coords], maxs[coords])  # điểm p nằm trong hộp bao dữ liệu
    offset = float(intercept @ weights)

    go_left = X[:, coords] @ weights < offset  # (x - p) . n < 0
    return HyperplaneNode(
        left=_build_node(X[go_left], current_height + 1, height_limit, extension_level, rng),
        right=_build_node(X[~go_left], current_height + 1, height_limit, extension_level, rng),
        coords=coords,
        weights=weights,
        offset=offset,
    )


def build_extended_itree(
    X: np.ndarray,
    height_limit: int,
    extension_level: int,
    rng: np.random.Generator,
) -> IsolationTree:
    root = _build_node(X, 0, height_limit, extension_level, rng)
    return IsolationTree(root=root, height_limit=height_limit)


def train_eif(
    X: np.ndarray,
    num_trees: int = 100,
    subsample_size: int = 256,
    extension_level: int | None = None,
    random_seed: int | None = None,
) -> ExtendedIsolationForest:
    """Dựng rừng EIF; extension_level=None nghĩa là mở rộng đầy đủ (d - 1)."""
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X.shape}")
    n_samples, n_features = X.shape
    if extension_level is None:
        extension_level = n_features - 1
    if not 0 <= extension_level <= n_features - 1:
        raise ValueError(f"extension_level must be in [0, {n_features - 1}], got {extension_level}")

    forest = ExtendedIsolationForest(
        num_trees=num_trees,
        subsample_size=min(subsample_size, n_samples),
        extension_level=extension_level,
        random_seed=random_seed,
    )
    rng = np.random.default_rng(random_seed)
    for _ in range(num_trees):
        indices = rng.choice(n_samples, size=forest.subsample_size, replace=False)
        forest.trees.append(build_extended_itree(X[indices], forest.height_limit, extension_level, rng))
    return forest


# Cho cả khối điểm đi xuống cây cùng lúc, cộng độ dài đường đi vào out
def _accumulate_path_lengths(
    node: ExtendedNode, X: np.ndarray, rows: np.ndarray, depth: int, out: np.ndarray
) -> None:
    if isinstance(node, ExternalNode):
        out[rows] += depth + average_path_length(node.size)  # số cạnh + c(Size)
        return
    go_left = X[np.ix_(rows, node.coords)] @ node.weights < node.offset
    if go_left.any():
        _accumulate_path_lengths(node.left, X, rows[go_left], depth + 1, out)
    if not go_left.all():
        _accumulate_path_lengths(node.right, X, rows[~go_left], depth + 1, out)


def eif_path_lengths(forest: ExtendedIsolationForest, X: np.ndarray) -> np.ndarray:
    """E(h(x)) của mọi điểm trong X."""
    if not forest.trees:
        raise ValueError("ExtendedIsolationForest has no trees. Train it before evaluating.")
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X.shape}")
    total = np.zeros(X.shape[0], dtype=np.float64)
    rows = np.arange(X.shape[0])
    for tree in forest.trees:
        _accumulate_path_lengths(tree.root, X, rows, 0, total)
    return total / len(forest.trees)


def evaluate_eif(forest: ExtendedIsolationForest, X: np.ndarray) -> np.ndarray:
    """Điểm bất thường s(x, psi) = 2^(-E(h(x)) / c(psi)), càng gần 1 càng bất thường."""
    avg_path = eif_path_lengths(forest, X)
    c_psi = average_path_length(forest.subsample_size)
    if c_psi == 0.0:
        return np.full(X.shape[0], 0.5)
    return 2.0 ** (-avg_path / c_psi)
