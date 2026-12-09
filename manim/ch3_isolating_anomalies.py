"""Chapter 3 - Isolating anomalies (random cuts -> a tree of partitions).

Preview:  manim -pql ch3_isolating_anomalies.py Ch3IsolatingAnomalies
Final:    manim -qh  ch3_isolating_anomalies.py Ch3IsolatingAnomalies

All cuts are hard-coded below (computed once with a seeded random isolation
process) so the animation is deterministic and easy to tweak. Coordinates are
DATA coordinates: hours in [0, 10], score in [0, 100]. A "cell" is the current
partition (x0, x1, y0, y1).
"""
import numpy as np
from manim import *

from common.data import (
    HIGH_SCORERS_LOW_HOURS, LOW_SCORERS_HIGH_HOURS, normal_points,
)
from common.narrated import NarratedScene
from common.plot import make_axes
from common.references import REF_ISOLATION_FOREST, ref_mobject
from common.style import ANOMALY_COLOR, BG_COLOR, DOT_RADIUS, NORMAL_COLOR

CUT_COLOR = YELLOW
N_NORMAL = 28                       # first 28 points are normal, last 7 anomalies
ANOM_TARGET = N_NORMAL              # (0.7, 91): the anomaly we isolate
NORMAL_TARGET = 6                   # (2.31, 27.8): the normal point we isolate

# Scene 3, anomaly: after the first cut (score 50, keep upper) it takes 2 more.
ANOMALY_CUTS = [("x", 3.0, "lo"), ("y", 89.0, "hi")]
# Scene 3, normal point: after the first cut (score 50, keep lower) it takes 9 more.
NORMAL_CUTS = [
    ("x", 5.85, "lo"), ("y", 18.89, "hi"), ("x", 0.70, "hi"),
    ("y", 26.08, "hi"), ("x", 3.98, "lo"), ("y", 43.99, "lo"),
    ("x", 2.77, "lo"), ("y", 35.41, "lo"), ("x", 2.05, "hi"),
]
# Scene 4: tree splits (root = score 50; level 2 = hours)
SPLIT_LOW_HOURS = 5.0     # inside score < 50
SPLIT_HIGH_HOURS = 3.0    # inside score >= 50 (same cut as in scene 3)


def inside(cell, p):
    x0, x1, y0, y1 = cell
    return x0 <= p[0] < x1 and y0 <= p[1] < y1


class Ch3IsolatingAnomalies(NarratedScene):
    def construct(self):
        self.title_card("Chapter 3", "Isolating anomalies")
        self.build_plot()
        self.scene1_few_and_different()
        self.scene2_first_split()
        self.scene3_keep_splitting()
        self.scene4_tree()
        self.scene5_name_it()
        self.clear_subtitle()
        self.play(FadeOut(*self.mobjects))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def build_plot(self):
        self.axes, self.x_label, self.y_label = make_axes()
        self.pts = (normal_points() + HIGH_SCORERS_LOW_HOURS
                    + LOW_SCORERS_HIGH_HOURS)
        self.dots = VGroup(*[
            Dot(self.axes.c2p(*p), radius=DOT_RADIUS, color=NORMAL_COLOR)
            for p in self.pts])
        self.normals = [self.dots[i] for i in range(N_NORMAL)]
        self.anoms = [self.dots[i] for i in range(N_NORMAL, len(self.pts))]
        self.cut_lines = []
        self.ncuts = 0

    def region_rect(self, x0, x1, y0, y1, color, opacity=0.15):
        p0, p1 = self.axes.c2p(x0, y0), self.axes.c2p(x1, y1)
        r = Rectangle(width=abs(p1[0] - p0[0]), height=abs(p1[1] - p0[1]),
                      stroke_width=0, fill_color=color, fill_opacity=opacity)
        return r.move_to((p0 + p1) / 2)

    def cut_segment(self, axis, v, cell, width=4):
        x0, x1, y0, y1 = cell
        if axis == "y":
            a, b = self.axes.c2p(x0, v), self.axes.c2p(x1, v)
        else:
            a, b = self.axes.c2p(v, y0), self.axes.c2p(v, y1)
        return Line(a, b, color=CUT_COLOR, stroke_width=width)

    # --- counter in the top-right corner (no LaTeX needed) -------------
    def show_counter(self, label, n, color):
        self.counter_color = color
        self.counter_label = Text(label, font_size=28)
        self.counter_num = Text(str(n), font_size=28, color=color)

        counter = VGroup(self.counter_label, self.counter_num)
        self.counter_num.next_to(self.counter_label, RIGHT, buff=0.2)
        counter.to_corner(UR, buff=0.8)

        return [FadeIn(self.counter_label), FadeIn(self.counter_num)]

    def set_counter(self, n):
        new = Text(str(n), font_size=28, color=self.counter_color)
        new.next_to(self.counter_label, RIGHT, buff=0.2)
        return Transform(self.counter_num, new)

    # --- one random cut: draw it, shrink the cell, dim what was cut away
    def do_cut(self, axis, v, keep, run=1.0):
        x0, x1, y0, y1 = self.cell
        if axis == "y":
            new = (x0, x1, v, y1) if keep == "hi" else (x0, x1, y0, v)
        else:
            new = (v, x1, y0, y1) if keep == "hi" else (x0, v, y0, y1)
        line = self.cut_segment(axis, v, self.cell)
        new_rect = self.region_rect(*new, GOLD, 0.12)
        dim = [d.animate.set_opacity(0.18)
               for d, p in zip(self.dots, self.pts)
               if inside(self.cell, p) and not inside(new, p)]
        self.ncuts += 1
        self.cut_lines.append(line)
        self.play(Create(line),
                  ReplacementTransform(self.cell_rect, new_rect),
                  self.set_counter(self.ncuts), *dim, run_time=run)
        self.cell, self.cell_rect = new, new_rect

    # ------------------------------------------------------------------
    # Scene 1: few and different
    # ------------------------------------------------------------------
    def scene1_few_and_different(self):
        self.next_section("scene1_few_different")
        with self.narration("Anomalies have two things in common", 10):
            self.play(
                Create(self.axes), FadeIn(self.x_label), FadeIn(self.y_label),
                LaggedStart(*[FadeIn(d, scale=0.3) for d in self.dots],
                            lag_ratio=0.03),
                run_time=2.5)

        with self.narration("They are few", 10):
            self.play(*self.show_counter("Anomalies", 0, ANOMALY_COLOR))
            for i, d in enumerate(self.anoms, 1):
                self.play(d.animate.set_color(ANOMALY_COLOR).scale(1.5),
                          self.set_counter(i), run_time=0.45)

        with self.narration("and different", 10):
            self.play(
                *[d.animate.set_opacity(0.25) for d in self.normals],
                *[Indicate(d, color=ANOMALY_COLOR, scale_factor=1.8)
                  for d in self.anoms],
                run_time=1.5)

        with self.narration(
            "This means they can be “isolated” more easily than normal points", 10
        ):
            self.play(*[d.animate.set_opacity(1) for d in self.normals])
            ring = Circle(radius=0.55, color=ANOMALY_COLOR)
            ring.move_to(self.anoms[0])
            self.play(Create(ring))
            self.wait(0.8)
            self.play(FadeOut(ring))

    # ------------------------------------------------------------------
    # Scene 2: the first random split (score = 50)
    # ------------------------------------------------------------------
    def scene2_first_split(self):
        self.next_section("scene2_first_split")
        ax = self.axes
        self.tick = Line(ax.c2p(-0.12, 50), ax.c2p(0.12, 50),
                         color=CUT_COLOR, stroke_width=4)
        self.lab50 = Text("50", font_size=26, color=CUT_COLOR)
        self.lab50.next_to(self.tick, LEFT, buff=0.15)

        with self.narration("Let’s pick a random score, something like 50", 10):
            # the algorithm does not know the anomalies: back to neutral grey
            self.play(
                *[d.animate.set_color(NORMAL_COLOR).scale(1 / 1.5)
                  for d in self.anoms],
                FadeOut(self.counter_label), FadeOut(self.counter_num))
            self.play(Create(self.tick), Write(self.lab50))

        self.cut50 = Line(ax.c2p(0, 50), ax.c2p(10, 50),
                          color=CUT_COLOR, stroke_width=4)
        with self.narration("Then, we split the students into 2 parts", 10):
            self.play(Create(self.cut50), run_time=1.5)

        self.rect_up = self.region_rect(0, 10, 50, 100, BLUE_C, 0.18)
        self.rect_low = self.region_rect(0, 10, 0, 50, ORANGE, 0.18)
        lab_up = Text("score ≥ 50", font_size=24).move_to(ax.c2p(8.6, 92))
        lab_low = Text("score < 50", font_size=24).move_to(ax.c2p(8.6, 6))
        self.lab_low = lab_low

        with self.narration("Students with score greater than or equal 50", 10):
            self.play(FadeIn(self.rect_up), FadeIn(lab_up))
        with self.narration("and students with score less than 50", 10):
            self.play(FadeOut(self.rect_up), FadeOut(lab_up),
                      FadeIn(self.rect_low), FadeIn(lab_low))

    # ------------------------------------------------------------------
    # Scene 3: keep splitting -> anomaly isolated fast, normal point slowly
    # ------------------------------------------------------------------
    def scene3_keep_splitting(self):
        self.next_section("scene3_keep_splitting")
        self.cut_lines = [self.cut50]
        self.ncuts = 1
        self.cell = (0, 10, 50, 100)
        self.cell_rect = self.region_rect(*self.cell, GOLD, 0.12)
        target = self.dots[ANOM_TARGET]

        with self.narration("Let’s keep splitting", 10):
            self.play(
                FadeOut(self.rect_low), FadeOut(self.lab_low),
                FadeIn(self.cell_rect),
                *[d.animate.set_opacity(0.18)
                  for d, p in zip(self.dots, self.pts) if p[1] < 50],
                *self.show_counter("Cuts", 1, YELLOW))
            for axis, v, keep in ANOMALY_CUTS:
                self.do_cut(axis, v, keep, run=1.3)
                self.wait(0.4)

        with self.narration("This student has been isolated with only three cuts", 10):
            self.play(target.animate.set_color(ANOMALY_COLOR).scale(1.6),
                      run_time=0.6)
            self.play(Flash(target, color=ANOMALY_COLOR, flash_radius=0.45),
                      Indicate(self.counter_num, color=ANOMALY_COLOR))

        # ---- now a normal student -------------------------------------
        tn = self.dots[NORMAL_TARGET]
        with self.narration("whereas a normal student takes many more", 10):
            # reset everything except the first cut (score = 50)
            self.play(
                *[FadeOut(l) for l in self.cut_lines[1:]],
                FadeOut(self.cell_rect),
                target.animate.set_color(NORMAL_COLOR).scale(1 / 1.6),
                *[d.animate.set_opacity(1) for d in self.dots],
                self.set_counter(1))
            self.cut_lines = [self.cut50]
            self.ncuts = 1
            self.cell = (0, 10, 0, 50)
            self.cell_rect = self.region_rect(*self.cell, GOLD, 0.12)
            self.play(
                FadeIn(self.cell_rect),
                *[d.animate.set_opacity(0.18)
                  for d, p in zip(self.dots, self.pts) if p[1] >= 50])
            self.play(Indicate(tn, color=CUT_COLOR, scale_factor=2))
            for i, (axis, v, keep) in enumerate(NORMAL_CUTS):
                self.do_cut(axis, v, keep, run=0.9 if i < 3 else 0.5)
            self.play(Flash(tn, color=CUT_COLOR, flash_radius=0.45),
                      Indicate(self.counter_num, color=CUT_COLOR))
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 4: the same cuts as a tree
    # ------------------------------------------------------------------
    def tnode(self, text, pos):
        box = RoundedRectangle(
            corner_radius=0.18, width=1.3, height=0.6, stroke_width=2,
            stroke_color=WHITE, fill_color=BG_COLOR, fill_opacity=1)
        return VGroup(box, Text(text, font_size=24)).move_to(pos)

    @staticmethod
    def tleaf(pos):
        return Square(0.7, stroke_color=GREY_B, stroke_width=2).move_to(pos)

    @staticmethod
    def tedge(a, b):
        return Line(a.get_bottom(), b.get_top(), color=GREY_B, stroke_width=2)

    @staticmethod
    def branch_label(a, b, text, side):
        mid = (a.get_bottom() + b.get_top()) / 2
        return Text(text, font_size=20, color=YELLOW).move_to(
            mid + side * 0.5)

    def scene4_tree(self):
        self.next_section("scene4_tree")
        ax = self.axes

        with self.narration(
            "To keep track of the partitions, we can use a tree structure", 10
        ):
            # reset the cuts, then make room for the tree on the right
            self.play(
                *[FadeOut(l) for l in self.cut_lines],
                FadeOut(self.cell_rect), FadeOut(self.tick),
                FadeOut(self.lab50), FadeOut(self.counter_label),
                FadeOut(self.counter_num),
                *[d.animate.set_opacity(1) for d in self.dots])
            plot = VGroup(ax, self.x_label, self.y_label, self.dots)
            self.play(plot.animate.scale(0.62).to_edge(LEFT, buff=0.4),
                      run_time=1.5)

        # tree geometry (right half of the frame)
        root = self.tnode("Score", [3.9, 2.4, 0])
        n_low = self.tnode("Hours", [2.4, 0.7, 0])    # score < 50
        n_high = self.tnode("Hours", [5.4, 0.7, 0])   # score >= 50
        leaves = [self.tleaf([x, -1.2, 0]) for x in (1.65, 3.15, 4.65, 6.15)]
        self.tree_group = VGroup(root, n_low, n_high, *leaves)

        with self.narration("where each internal node picks an attribute", 10):
            self.play(Create(root), run_time=1.2)

        with self.narration("and a splitting value", 10):
            tick = Line(ax.c2p(-0.12, 50), ax.c2p(0.12, 50),
                        color=CUT_COLOR, stroke_width=4)
            lab50 = Text("50", font_size=20, color=CUT_COLOR)
            lab50.next_to(tick, LEFT, buff=0.1)
            val_root = Text("50", font_size=24, color=CUT_COLOR)
            val_root.next_to(root, RIGHT, buff=0.15)
            self.play(Create(tick), Write(lab50), Write(val_root))

        # --- silent: split on the graph and grow the tree in parallel ----
        self.clear_subtitle()
        cut_root = self.cut_segment("y", 50, (0, 10, 0, 100), width=3)
        e1, e2 = self.tedge(root, n_low), self.tedge(root, n_high)
        b1 = self.branch_label(root, n_low, "< 50", LEFT)
        b2 = self.branch_label(root, n_high, "≥ 50", RIGHT)
        self.play(Create(cut_root), Create(e1), Create(e2),
                  FadeIn(n_low), FadeIn(n_high), Write(b1), Write(b2),
                  run_time=2)

        splits = [
            # (graph cut, internal node, hours value, leaves, labels)
            (self.cut_segment("x", SPLIT_LOW_HOURS, (0, 10, 0, 50), 3),
             n_low, SPLIT_LOW_HOURS, leaves[0:2]),
            (self.cut_segment("x", SPLIT_HIGH_HOURS, (0, 10, 50, 100), 3),
             n_high, SPLIT_HIGH_HOURS, leaves[2:4]),
        ]
        for seg, node, hv, lv in splits:
            val = Text(f"{hv:g}", font_size=24, color=CUT_COLOR)
            val.next_to(node, RIGHT, buff=0.15)
            edges = [self.tedge(node, lv[0]), self.tedge(node, lv[1])]
            labs = [self.branch_label(node, lv[0], f"< {hv:g}", LEFT),
                    self.branch_label(node, lv[1], f"≥ {hv:g}", RIGHT)]
            self.play(Create(seg), Write(val), *[Create(e) for e in edges],
                      *[FadeIn(l) for l in lv], *[Write(t) for t in labs],
                      run_time=2)
            self.wait(0.3)

        # --- leaves store the partition size ------------------------------
        cells = [
            (0, SPLIT_LOW_HOURS, 0, 50), (SPLIT_LOW_HOURS, 10, 0, 50),
            (0, SPLIT_HIGH_HOURS, 50, 100), (SPLIT_HIGH_HOURS, 10, 50, 100),
        ]
        colors = [BLUE_C, GREEN_C, ORANGE, PURPLE_C]
        with self.narration("Each leaf node stores the partition size", 10):
            rects = []
            for leaf, cell, col in zip(leaves, cells, colors):
                size = sum(inside(cell, p) for p in self.pts)
                rect = self.region_rect(*cell, col, 0.22)
                rects.append(rect)
                self.play(FadeIn(rect),
                          Write(Text(str(size), font_size=26).move_to(leaf)),
                          run_time=0.8)
            self.wait(1)
            self.play(*[FadeOut(r) for r in rects])

    # ------------------------------------------------------------------
    # Scene 5: name the structure (+ on-screen citation)
    # ------------------------------------------------------------------
    def scene5_name_it(self):
        self.next_section("scene5_name_it")
        box = SurroundingRectangle(self.tree_group, color=GREY_B, buff=0.35,
                                   corner_radius=0.15, stroke_width=2)
        title = Text("Isolation Tree", weight=BOLD, font_size=36)
        title.next_to(box, UP, buff=0.2)
        ref = ref_mobject(REF_ISOLATION_FOREST)
        with self.narration("This structure is called an Isolation Tree", 10):
            self.play(Create(box), Write(title), FadeIn(ref))
            self.wait(1.5)