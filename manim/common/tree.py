"""Isolation-tree drawing helpers + the cut sequences shared by chapters 3-5."""
import numpy as np
from manim import (
    Line, RoundedRectangle, Square, Text, VGroup, WHITE, YELLOW, GREY_B,
    LEFT, RIGHT,
)

from .style import BG_COLOR

CUT_COLOR = YELLOW
N_NORMAL = 28                 # first 28 points are normal, last 7 anomalies
ANOM_TARGET = N_NORMAL        # (0.7, 91)
NORMAL_TARGET = 6             # (2.31, 27.8)

ROOT_SCORE = 50
SPLIT_LOW_HOURS = 5.0         # inside score < 50
SPLIT_HIGH_HOURS = 3.0        # inside score >= 50

# (axis, value, side kept) -- the first cut (score 50) included
ANOMALY_PATH = [("y", 50.0, "hi"), ("x", 3.0, "lo"), ("y", 89.0, "hi")]
NORMAL_PATH = [
    ("y", 50.0, "lo"), ("x", 5.85, "lo"), ("y", 18.89, "hi"), ("x", 0.70, "hi"),
    ("y", 26.08, "hi"), ("x", 3.98, "lo"), ("y", 43.99, "lo"),
    ("x", 2.77, "lo"), ("y", 35.41, "lo"), ("x", 2.05, "hi"),
]

LEAF_CELLS = [
    (0, SPLIT_LOW_HOURS, 0, ROOT_SCORE), (SPLIT_LOW_HOURS, 10, 0, ROOT_SCORE),
    (0, SPLIT_HIGH_HOURS, ROOT_SCORE, 100), (SPLIT_HIGH_HOURS, 10, ROOT_SCORE, 100),
]


def inside(cell, p):
    x0, x1, y0, y1 = cell
    return x0 <= p[0] < x1 and y0 <= p[1] < y1


def leaf_sizes(pts):
    return [sum(inside(c, p) for p in pts) for c in LEAF_CELLS]


# ---------------------------------------------------------------- shapes
def tnode(text, pos, w=1.3):
    box = RoundedRectangle(
        corner_radius=0.18, width=w, height=0.6, stroke_width=2,
        stroke_color=WHITE, fill_color=BG_COLOR, fill_opacity=1)
    return VGroup(box, Text(text, font_size=24)).move_to(pos)


def tleaf(pos):
    return Square(0.7, stroke_color=GREY_B, stroke_width=2).move_to(pos)


def tedge(a, b):
    return Line(a.get_bottom(), b.get_top(), color=GREY_B, stroke_width=2)


def branch_label(a, b, text, side):
    mid = (a.get_bottom() + b.get_top()) / 2
    return Text(text, font_size=20, color=CUT_COLOR).move_to(mid + side * 0.5)


def make_tree(cx=0.0, top=2.8, sizes=None):
    """The 7-node isolation tree (height limit 2), centred on x = cx."""
    root = tnode("Score", [cx, top, 0])
    n_low = tnode("Hours", [cx - 2.1, top - 1.5, 0])
    n_high = tnode("Hours", [cx + 2.1, top - 1.5, 0])
    leaves = [tleaf([cx + dx, top - 3.0, 0]) for dx in (-3.1, -1.1, 1.1, 3.1)]

    edges = [tedge(root, n_low), tedge(root, n_high),
             tedge(n_low, leaves[0]), tedge(n_low, leaves[1]),
             tedge(n_high, leaves[2]), tedge(n_high, leaves[3])]
    labels = [
        branch_label(root, n_low, f"< {ROOT_SCORE}", LEFT),
        branch_label(root, n_high, f"≥ {ROOT_SCORE}", RIGHT),
        branch_label(n_low, leaves[0], f"< {SPLIT_LOW_HOURS:g}", LEFT),
        branch_label(n_low, leaves[1], f"≥ {SPLIT_LOW_HOURS:g}", RIGHT),
        branch_label(n_high, leaves[2], f"< {SPLIT_HIGH_HOURS:g}", LEFT),
        branch_label(n_high, leaves[3], f"≥ {SPLIT_HIGH_HOURS:g}", RIGHT),
    ]
    values = [
        Text(f"{ROOT_SCORE}", font_size=24, color=CUT_COLOR).next_to(root, RIGHT, buff=0.15),
        Text(f"{SPLIT_LOW_HOURS:g}", font_size=24, color=CUT_COLOR).next_to(n_low, RIGHT, buff=0.15),
        Text(f"{SPLIT_HIGH_HOURS:g}", font_size=24, color=CUT_COLOR).next_to(n_high, RIGHT, buff=0.15),
    ]
    size_labels = []
    if sizes is not None:
        size_labels = [Text(str(n), font_size=26).move_to(l)
                       for n, l in zip(sizes, leaves)]
    group = VGroup(*edges, root, n_low, n_high, *leaves, *labels, *values,
                   *size_labels)
    return dict(root=root, n_low=n_low, n_high=n_high, leaves=leaves,
                edges=edges, labels=labels, values=values,
                size_labels=size_labels, group=group)