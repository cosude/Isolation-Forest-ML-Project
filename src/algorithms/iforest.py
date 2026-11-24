from __future__ import annotations
import numpy as np
from src.structures import IsolationForest
from .itree import build_itree
from .scoring import anomaly_score, path_length

def train_iforest(
    X: np.ndarray,
    num_trees: int = 100,
    subsample_size: int = 256,
    random_seed: int | None = None,
) -> IsolationForest:
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X.shape}")

    n_samples = X.shape[0]
    effective_psi = min(subsample_size, n_samples)

    forest = IsolationForest(
        num_trees=num_trees,
        subsample_size=effective_psi,
        random_seed=random_seed,
    )

    rng = np.random.default_rng(random_seed)
    height_limit = forest.height_limit

    for _ in range(num_trees):
        indices = rng.choice(n_samples, size=effective_psi, replace=False)
        X_sub = X[indices]
        tree = build_itree(X_sub, height_limit=height_limit, rng=rng)
        forest.trees.append(tree)

    return forest

def evaluate_iforest(forest: IsolationForest, X: np.ndarray) -> np.ndarray:
    if not forest.trees:
        raise ValueError("IsolationForest has no trees. Train it before evaluating.")
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X.shape}")

    n_samples = X.shape[0]
    n_trees = len(forest.trees)
    scores = np.empty(n_samples, dtype=np.float64)

    for i in range(n_samples):
        x = X[i]
        total_path = sum(path_length(x, tree.root, 0) for tree in forest.trees)
        avg_h = total_path / n_trees
        scores[i] = anomaly_score(avg_h, forest.subsample_size)

    return scores

def top_anomalies(scores: np.ndarray, m: int) -> np.ndarray:
    return np.argsort(scores)[::-1][:m]