from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Union

import numpy as np

from .isolation_tree import IsolationTree
from .node import ExternalNode


@dataclass(slots=True)
class HyperplaneNode:
    """Nút trong của cây EIF: chia dữ liệu bằng siêu phẳng (x - p) . n < 0.

    Chỉ lưu các thành phần khác 0 của vector pháp tuyến n (coords, weights) để
    tiết kiệm bộ nhớ khi mức mở rộng nhỏ; offset = p . n.
    Điểm x đi sang trái khi x[coords] . weights < offset.
    """
    left: ExtendedNode
    right: ExtendedNode
    coords: np.ndarray
    weights: np.ndarray
    offset: float


ExtendedNode = Union[ExternalNode, HyperplaneNode]


@dataclass(slots=True)
class ExtendedIsolationForest:
    num_trees: int = 100
    subsample_size: int = 256
    extension_level: int = 0  # 0: cắt song song trục như iForest; d - 1: siêu phẳng đầy đủ
    random_seed: int | None = None
    trees: list[IsolationTree] = field(default_factory=list)

    @property
    def height_limit(self) -> int:
        return math.ceil(math.log2(self.subsample_size))
