"""The toy dataset used across chapters (hours studied, exam score).

Fixed seed => the same points every render, and later chapters
(common methods, isolation forest) can reuse exactly the same cloud.
Axes ranges assumed by the scenes: hours in [0, 10], score in [0, 100].
"""
import numpy as np

# Hand-placed anomalies (hours, score)
HIGH_SCORERS_LOW_HOURS = [(0.7, 91), (1.9, 87), (1.2, 77)]
LOW_SCORERS_HIGH_HOURS = [(4.4, 8), (6.1, 5), (7.6, 34), (9.0, 20)]


def normal_points(n=28, seed=7):
    """Points along score ~ 10 + 11 * hours with some noise.

    The first two rows are the table entries from Scene 1
    (Student 1 = 5h / 76, Student 2 = 7h / 81).
    """
    rng = np.random.default_rng(seed)
    hours = rng.uniform(0.3, 7.0, n - 2)
    noise = np.clip(rng.normal(0, 5, n - 2), -11, 11)
    score = np.clip(10 + 11 * hours + noise, 3, 97)
    pts = [(5.0, 76.0), (7.0, 81.0)]
    pts += list(zip(hours.tolist(), score.tolist()))
    return pts


def all_anomalies():
    return HIGH_SCORERS_LOW_HOURS + LOW_SCORERS_HIGH_HOURS


# ---------------------------------------------------------------------------
# Chapter 2 helpers (clustering illustration)
# ---------------------------------------------------------------------------
# Screen-proportional scaling (x_length=9 for 10 hours, y_length=4.8 for 100 score)
# so that "close" in the code means "close" on screen.
_SCREEN = np.array([9 / 10, 4.8 / 100])


def two_clusters(points):
    """Split the NORMAL points into two clusters at the largest gap along
    their main direction (a 1-D natural break), so the groups are visually
    separated on screen.

    Returns (labels, centroids in data units). Cluster 0 is the lower-left
    one. Anomalies are intentionally left out: in the video they are the
    points that do not belong to any cluster.
    """
    pts = np.array(points)
    P = pts * _SCREEN
    centered = P - P.mean(axis=0)
    axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    proj = centered @ axis
    srt = np.sort(proj)
    cut = np.diff(srt).argmax()
    labels = (proj > (srt[cut] + srt[cut + 1]) / 2).astype(int)
    if pts[labels == 0, 0].mean() > pts[labels == 1, 0].mean():
        labels = 1 - labels
    cents = np.array([pts[labels == k].mean(axis=0) for k in (0, 1)])
    return labels, cents


def assign(points, centroids):
    """Nearest-centroid label for new points (screen-proportional distance)."""
    X = np.array(points) * _SCREEN
    C = np.array(centroids) * _SCREEN
    return np.linalg.norm(X[:, None] - C[None], axis=2).argmin(axis=1)


def extra_points(n=90, seed=11):
    """More 'students' following the same trend (for the 'many students' beat)."""
    rng = np.random.default_rng(seed)
    hours = rng.uniform(0.3, 7.2, n)
    noise = np.clip(rng.normal(0, 5.5, n), -12, 12)
    score = np.clip(10 + 11 * hours + noise, 3, 97)
    return list(zip(hours.tolist(), score.tolist()))


def third_feature(n, seed=5):
    """A third made-up factor (e.g. sleep hours), in [1, 9]."""
    return np.random.default_rng(seed).uniform(1, 9, n)