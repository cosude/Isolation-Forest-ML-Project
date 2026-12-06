"""A tiny, deterministic Isolation Forest used for the chapter 5 animation.

Features: x = hours (0), y = score (1), as in the rest of the video.
Every tree: random starting attribute, then the attribute alternates with depth;
the cut value is uniform between the min and max of the current partition.
"""
import numpy as np

from .data import HIGH_SCORERS_LOW_HOURS, LOW_SCORERS_HIGH_HOURS, normal_points

EULER_GAMMA = 0.5772156649
N_TREES = 4
PSI = 8            # students per tree  (log2(8) = 3 -> height limit 3)
MAX_DEPTH = 3
FOREST_SEED = 37809   # chosen so the 7 anomalies rank on top with a clear gap


def all_points():
    return normal_points() + HIGH_SCORERS_LOW_HOURS + LOW_SCORERS_HIGH_HOURS


def c_of_n(n):
    if n <= 1:
        return 0.0
    return 2 * (np.log(n - 1) + EULER_GAMMA) - 2 * (n - 1) / n


def _build(pts, idxs, depth, attr, cell, rng, counter):
    node = dict(id=counter[0], depth=depth, size=len(idxs), idxs=list(idxs),
                cell=cell, leaf=True)
    counter[0] += 1
    if depth >= MAX_DEPTH or len(idxs) <= 1:
        return node
    vals = [pts[i][attr] for i in idxs]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return node
    v = float(rng.uniform(lo, hi))
    left = [i for i in idxs if pts[i][attr] < v]
    right = [i for i in idxs if pts[i][attr] >= v]
    x0, x1, y0, y1 = cell
    if attr == 0:
        cl, cr = (x0, v, y0, y1), (v, x1, y0, y1)
    else:
        cl, cr = (x0, x1, y0, v), (x0, x1, v, y1)
    node.update(leaf=False, attr=attr, value=v)
    node["left"] = _build(pts, left, depth + 1, 1 - attr, cl, rng, counter)
    node["right"] = _build(pts, right, depth + 1, 1 - attr, cr, rng, counter)
    return node


def build_forest(seed=FOREST_SEED, n_trees=N_TREES, psi=PSI):
    pts = all_points()
    rng = np.random.default_rng(seed)
    trees = []
    for _ in range(n_trees):
        subset = sorted(rng.choice(len(pts), psi, replace=False).tolist())
        attr0 = int(rng.integers(0, 2))
        root = _build(pts, subset, 0, attr0, (0, 10, 0, 100), rng, [0])
        trees.append(dict(root=root, subset=subset))
    return trees


def trace(root, p):
    """Nodes visited by point p, ending at its leaf."""
    path, node = [root], root
    while not node["leaf"]:
        node = node["left"] if p[node["attr"]] < node["value"] else node["right"]
        path.append(node)
    return path


def path_estimate(root, p):
    leaf = trace(root, p)[-1]
    return leaf["depth"] + c_of_n(leaf["size"])


def scores(trees, pts=None):
    pts = pts or all_points()
    return np.array([np.mean([path_estimate(t["root"], p) for t in trees])
                     for p in pts])