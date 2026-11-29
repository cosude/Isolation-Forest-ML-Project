from __future__ import annotations
import math
import numpy as np
from src.structures import ExternalNode, Node

def average_path_length(n: int) -> float:
    if n > 2:
        harmonic = math.log(n - 1) + np.euler_gamma
        return 2.0 * harmonic - (2.0 * (n - 1) / n)
    if n == 2:
        return 1.0
    return 0.0

def path_length(x: np.ndarray, node: Node, current_length: int = 0) -> float:
    if isinstance(node, ExternalNode):
        return current_length + average_path_length(node.size)

    att = node.split_att

    if x[att] < node.split_value:
        return path_length(x, node.left, current_length + 1)
    
    return path_length(x, node.right, current_length + 1)

def anomaly_score(avg_path_length: float, subsample_size: int) -> float:
    c_psi = average_path_length(subsample_size)
    if c_psi == 0.0:
        return 0.5
    return 2.0 ** (-avg_path_length / c_psi)