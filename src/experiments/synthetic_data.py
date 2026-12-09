"""
Dữ liệu 2 chiều tự sinh để thấy hạn chế của cách cắt song song trục (mục 1.7, Limitation 1).

Mỗi hàm trả về (X, y) với y = 1 là điểm bất thường, cùng định dạng với load_benchmark.

* two_blobs: hai cụm Gaussian ở (-a, -a) và (a, a); điểm bất thường đặt ở hai góc
  còn lại (-a, a) và (a, -a). Chiếu lên từng trục, các góc này trùng với vùng của
  dữ liệu bình thường, nên iForest tạo ra "ghost cluster" có điểm thấp ở đó.
* ring: dữ liệu bình thường nằm trên vòng tròn bán kính r; điểm bất thường ở tâm,
  nơi bị dữ liệu bình thường bao quanh theo mọi hướng.
"""
from __future__ import annotations

import numpy as np


def two_blobs(
    n_normal: int = 1000,
    n_anomalies: int = 20,
    distance: float = 4.0,
    sigma: float = 1.5,
    anomaly_sigma: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    half = n_normal // 2
    normal = np.vstack([
        rng.normal([-distance, -distance], sigma, size=(half, 2)),
        rng.normal([distance, distance], sigma, size=(n_normal - half, 2)),
    ])
    half_a = n_anomalies // 2
    anomalies = np.vstack([
        rng.normal([-distance, distance], anomaly_sigma, size=(half_a, 2)),
        rng.normal([distance, -distance], anomaly_sigma, size=(n_anomalies - half_a, 2)),
    ])
    return _stack(normal, anomalies)


def ring(
    n_normal: int = 1000,
    n_anomalies: int = 20,
    radius: float = 5.0,
    width: float = 0.3,
    anomaly_sigma: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_normal)
    radii = radius + rng.normal(0.0, width, size=n_normal)
    normal = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    anomalies = rng.normal(0.0, anomaly_sigma, size=(n_anomalies, 2))
    return _stack(normal, anomalies)


def _stack(normal: np.ndarray, anomalies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.vstack([normal, anomalies])
    y = np.concatenate([np.zeros(len(normal), dtype=np.int8), np.ones(len(anomalies), dtype=np.int8)])
    return X, y


SYNTHETIC_DATASETS = {"two_blobs": two_blobs, "ring": ring}
