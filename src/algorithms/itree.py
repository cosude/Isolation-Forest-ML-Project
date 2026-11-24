from __future__ import annotations
import numpy as np
from src.structures import ExternalNode, InternalNode, IsolationTree, Node

def _build_node(
    X: np.ndarray,
    current_height: int,
    height_limit: int,
    rng: np.random.Generator,
) -> Node:
    n_samples = X.shape[0]

    if current_height >= height_limit or n_samples <= 1:
        return ExternalNode(size=n_samples)

    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    valid_attributes = np.flatnonzero(mins < maxs)

    if valid_attributes.size == 0:
        return ExternalNode(size=n_samples)

    split_att = int(rng.choice(valid_attributes))
    split_value = float(rng.uniform(mins[split_att], maxs[split_att]))

    left_mask = X[:, split_att] < split_value
    X_left = X[left_mask]
    X_right = X[~left_mask]

    return InternalNode(
        left=_build_node(X_left, current_height + 1, height_limit, rng),
        right=_build_node(X_right, current_height + 1, height_limit, rng),
        split_att=split_att,
        split_value=split_value,
    )

def build_itree(
    X: np.ndarray,
    height_limit: int,
    rng: np.random.Generator,
) -> IsolationTree:
    root = _build_node(X, current_height=0, height_limit=height_limit, rng=rng)
    return IsolationTree(root=root, height_limit=height_limit)