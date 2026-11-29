from __future__ import annotations
import math
from dataclasses import dataclass, field
from .isolation_tree import IsolationTree

@dataclass(slots=True)
class IsolationForest:
    num_trees: int = 100
    subsample_size: int = 256
    random_seed: int | None = None
    trees: list[IsolationTree] = field(default_factory=list)

    @property
    def height_limit(self) -> int:
        return math.ceil(math.log2(self.subsample_size))