"""
Các hằng số và hàm dùng chung cho các script thí nghiệm trong src/experiments.

Cách dùng trong script khác:
    from src.experiments.common import load_benchmark, iforest_scores
    X, y = load_benchmark("http")
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.algorithms import average_path_length
from src.structures import ExternalNode, IsolationForest, Node

REPO_ROOT = Path(__file__).resolve().parents[2]  # thư mục gốc của repo
BENCHMARK_DIR = REPO_ROOT / "data" / "benchmarks"  # dữ liệu tải về, không đưa lên GitHub
RESULTS_DIR = REPO_ROOT / "data" / "results"  # kết quả thí nghiệm
METADATA_FILE = BENCHMARK_DIR / "datasets.json"  # nguồn và kích thước từng bộ dữ liệu

# Bảng 2 của bài báo: n số điểm, d số thuộc tính, ratio tỉ lệ bất thường
PAPER_DATASETS: dict[str, dict[str, float | int | str]] = {
    "http": {"name": "Http", "n": 567497, "d": 3, "ratio": 0.004},
    "forestcover": {"name": "ForestCover", "n": 286048, "d": 10, "ratio": 0.009},
    "mulcross": {"name": "Mulcross", "n": 262144, "d": 4, "ratio": 0.10},
    "smtp": {"name": "Smtp", "n": 95156, "d": 3, "ratio": 0.0003},
    "shuttle": {"name": "Shuttle", "n": 49097, "d": 9, "ratio": 0.07},
    "mammography": {"name": "Mammography", "n": 11183, "d": 6, "ratio": 0.02},
    "annthyroid": {"name": "Annthyroid", "n": 6832, "d": 6, "ratio": 0.07},
    "satellite": {"name": "Satellite", "n": 6435, "d": 36, "ratio": 0.32},
    "pima": {"name": "Pima", "n": 768, "d": 8, "ratio": 0.35},
    "breastw": {"name": "Breastw", "n": 683, "d": 9, "ratio": 0.35},
    "arrhythmia": {"name": "Arrhythmia", "n": 452, "d": 274, "ratio": 0.15},
    "ionosphere": {"name": "Ionosphere", "n": 351, "d": 32, "ratio": 0.36},
}


# Đường dẫn tới file của một bộ dữ liệu, ví dụ data/benchmarks/http.npz
def benchmark_path(key: str) -> Path:
    return BENCHMARK_DIR / f"{key}.npz"


# Nạp một bộ đã tải về; X là ma trận n x d, y là nhãn (1 bất thường, 0 bình thường)
def load_benchmark(key: str) -> tuple[np.ndarray, np.ndarray]:
    path = benchmark_path(key)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.experiments.download_datasets` first."
        )
    with np.load(path, allow_pickle=False) as data:
        return data["X"].astype(np.float64), data["y"].astype(np.int8)


# Đọc datasets.json; trả về dict rỗng nếu chưa tải dữ liệu
def load_metadata() -> dict:
    if METADATA_FILE.exists():
        return json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    return {}


# Lấy ngẫu nhiên tối đa max_samples điểm mà vẫn giữ tỉ lệ bất thường, dùng khi chạy thử nhanh
def stratified_subsample(
    X: np.ndarray, y: np.ndarray, max_samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    n = X.shape[0]
    if max_samples >= n:
        return X, y
    keep: list[np.ndarray] = []
    for label in (0, 1):  # lấy riêng trong nhóm bình thường và nhóm bất thường
        idx = np.flatnonzero(y == label)
        k = max(1, round(max_samples * idx.size / n)) if idx.size else 0
        keep.append(rng.choice(idx, size=min(k, idx.size), replace=False))
    selected = np.sort(np.concatenate(keep))
    return X[selected], y[selected]


# Cho cả nhóm điểm rows đi xuống cây cùng lúc, cộng độ dài đường đi vào out (Thuật toán 3 của bài báo)
def _accumulate_path_lengths(
    node: Node, X: np.ndarray, rows: np.ndarray, depth: int, out: np.ndarray
) -> None:
    if isinstance(node, ExternalNode):
        out[rows] += depth + average_path_length(node.size)  # tới lá: số cạnh + c(Size)
        return
    go_left = X[rows, node.split_att] < node.split_value  # x[q] < p thì sang trái
    if go_left.any():
        _accumulate_path_lengths(node.left, X, rows[go_left], depth + 1, out)
    if not go_left.all():
        _accumulate_path_lengths(node.right, X, rows[~go_left], depth + 1, out)


# Điểm bất thường s cho mọi điểm của X; kết quả như evaluate_iforest của nhóm (lệch dưới 1e-15)
# nhưng duyệt mỗi cây một lần cho cả khối điểm nên nhanh hơn nhiều trên dữ liệu lớn
def iforest_scores(forest: IsolationForest, X: np.ndarray) -> np.ndarray:
    if not forest.trees:
        raise ValueError("IsolationForest has no trees. Train it before evaluating.")
    total = np.zeros(X.shape[0], dtype=np.float64)
    rows = np.arange(X.shape[0])
    for tree in forest.trees:
        _accumulate_path_lengths(tree.root, X, rows, 0, total)
    avg_path = total / len(forest.trees)  # E(h(x))
    c_psi = average_path_length(forest.subsample_size)  # c(psi)
    if c_psi == 0.0:
        return np.full(X.shape[0], 0.5)
    return 2.0 ** (-avg_path / c_psi)  # công thức (2): s = 2^(-E(h(x)) / c(psi))
