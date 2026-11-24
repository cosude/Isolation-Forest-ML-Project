from __future__ import annotations
from dataclasses import dataclass
from typing import Union

@dataclass(slots=True)
class ExternalNode:
    size: int

@dataclass(slots=True)
class InternalNode:
    left: Node
    right: Node
    split_att: int
    split_value: float

Node = Union[ExternalNode, InternalNode]