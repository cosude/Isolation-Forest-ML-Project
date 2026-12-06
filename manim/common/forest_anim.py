"""Manim drawing helpers for the Isolation Forest of common/forest.py."""
import numpy as np
from manim import (
    Axes, Circle, Dot, GREY_B, Line, Square, Text, VGroup, WHITE, YELLOW,
)

from .style import BG_COLOR, NORMAL_COLOR


def _preorder(n, out):
    out.append(n)
    if not n["leaf"]:
        _preorder(n["left"], out)
        _preorder(n["right"], out)
    return out


def _layout(root, leaf_dx=0.45, dy=0.8):
    """x = in-order leaf slots (internal nodes centred over children),
    y = -depth. Root ends up at (0, 0)."""
    counter, pos = [0], {}

    def rec(n):
        if n["leaf"]:
            x = counter[0] * leaf_dx
            counter[0] += 1
        else:
            x = (rec(n["left"]) + rec(n["right"])) / 2
        pos[n["id"]] = np.array([x, -n["depth"] * dy, 0.0])
        return x

    rec(root)
    shift = pos[root["id"]][0]
    for k in pos:
        pos[k][0] -= shift
    return pos


def make_tree_mobs(root, scale=1.0, root_pos=(0, 0, 0)):
    """Build (but do not add) all mobjects of one isolation tree.

    Returns a dict with:
      nodes: node dicts in preorder      mob[id]: circle (internal) / square (leaf)
      edge[id]: line from the parent     txt[id]: leaf size label
      all: every mobject in a FIXED order (edges, nodes, texts), so two trees
           built from the same structure can be morphed into each other.
    """
    nodes = _preorder(root, [])
    pos = _layout(root)
    mob, edge, txt, parent = {}, {}, {}, {}
    for n in nodes:
        if not n["leaf"]:
            parent[n["left"]["id"]] = n["id"]
            parent[n["right"]["id"]] = n["id"]
    for n in nodes:
        p = pos[n["id"]]
        if n["leaf"]:
            mob[n["id"]] = Square(
                0.34, stroke_color=GREY_B, stroke_width=2,
                fill_color=BG_COLOR, fill_opacity=1).move_to(p)
            txt[n["id"]] = Text(str(n["size"]), font_size=16).move_to(p)
        else:
            mob[n["id"]] = Circle(
                radius=0.14, stroke_color=WHITE, stroke_width=2,
                fill_color=BG_COLOR, fill_opacity=1).move_to(p)
        if n["id"] in parent:
            edge[n["id"]] = Line(pos[parent[n["id"]]], p, color=GREY_B,
                                 stroke_width=2)
    ordered = ([edge[n["id"]] for n in nodes if n["id"] in edge]
               + [mob[n["id"]] for n in nodes]
               + [txt[n["id"]] for n in nodes if n["id"] in txt])
    group = VGroup(*ordered)
    group.scale(scale, about_point=np.array([0.0, 0.0, 0.0]))
    group.shift(np.array(root_pos, dtype=float) - mob[root["id"]].get_center())
    return dict(nodes=nodes, mob=mob, edge=edge, txt=txt, all=ordered,
                group=group, root=root)


def level_items(tree, depth):
    """Mobjects (edge, node, leaf label) of all nodes at the given depth."""
    items = []
    for n in tree["nodes"]:
        if n["depth"] == depth:
            if n["id"] in tree["edge"]:
                items.append(tree["edge"][n["id"]])
            items.append(tree["mob"][n["id"]])
            if n["id"] in tree["txt"]:
                items.append(tree["txt"][n["id"]])
    return items


def make_mini(center, subset, color, pts, w=2.8, h=1.5):
    """Small scatter plot of all students; `subset` highlighted in `color`."""
    ax = Axes(
        x_range=[0, 10, 1], y_range=[0, 100, 10], x_length=w, y_length=h,
        tips=False,
        axis_config={"include_numbers": False, "include_ticks": False,
                     "stroke_color": GREY_B, "stroke_width": 2},
    ).move_to(center)
    sub = set(subset)
    dots = VGroup(*[
        Dot(ax.c2p(*p), radius=0.055 if i in sub else 0.035,
            color=color if i in sub else NORMAL_COLOR)
        .set_opacity(1 if i in sub else 0.25)
        for i, p in enumerate(pts)])
    return ax, dots


def mini_cut_line(ax, node):
    """Cut of an internal node, drawn inside that node's partition."""
    x0, x1, y0, y1 = node["cell"]
    v = node["value"]
    if node["attr"] == 0:
        a, b = ax.c2p(v, y0), ax.c2p(v, y1)
    else:
        a, b = ax.c2p(x0, v), ax.c2p(x1, v)
    return Line(a, b, color=YELLOW, stroke_width=2.5)