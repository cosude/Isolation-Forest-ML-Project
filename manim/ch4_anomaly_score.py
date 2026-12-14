"""Chapter 4 - Anomaly score (path length, height limit, estimating c(n)).

Preview:  manim -pql ch4_anomaly_score.py Ch4AnomalyScore
Final:    manim -qh  ch4_anomaly_score.py Ch4AnomalyScore

Formulas use LaTeX (MathTex). If LaTeX is not installed the code falls back to
plain Text, so the scene still renders (just less pretty).
"""
import numpy as np
from manim import *

from common.data import HIGH_SCORERS_LOW_HOURS, LOW_SCORERS_HIGH_HOURS, normal_points
from common.math_text import tex_or_text
from common.narrated import NarratedScene
from common.plot import make_axes
from common.references import REF_PREISS, ref_mobject
from common.style import ANOMALY_COLOR, BG_COLOR, DOT_RADIUS, NORMAL_COLOR
from common.tree import (
    ANOM_TARGET, ANOMALY_PATH, CUT_COLOR, NORMAL_PATH, NORMAL_TARGET,
    inside, leaf_sizes, make_tree,
)

EULER_GAMMA = 0.5772156649


def c_of_n(n: int) -> float:
    """Average path length of an unsuccessful BST search (Isolation Forest paper,
    Eq. 1) with the harmonic number approximated by ln(i) + gamma."""
    if n <= 1:
        return 0.0
    return 2 * (np.log(n - 1) + EULER_GAMMA) - 2 * (n - 1) / n


class Ch4AnomalyScore(NarratedScene):
    def construct(self):
        self.title_card("Chapter 4", "Anomaly score")
        self.build_scene()
        self.scene1_path_length()
        self.scene2_height_limit()
        self.scene3_unbuilt_subtrees()
        self.clear_subtitle()
        self.play(FadeOut(*self.mobjects))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def region_rect(self, x0, x1, y0, y1, color, opacity=0.12):
        p0, p1 = self.axes.c2p(x0, y0), self.axes.c2p(x1, y1)
        r = Rectangle(width=abs(p1[0] - p0[0]), height=abs(p1[1] - p0[1]),
                      stroke_width=0, fill_color=color, fill_opacity=opacity)
        return r.move_to((p0 + p1) / 2)

    def cut_anims(self, axis, v, keep):
        """Animations for one cut on the graph (updates the current cell)."""
        x0, x1, y0, y1 = self.cell
        if axis == "y":
            line = Line(self.axes.c2p(x0, v), self.axes.c2p(x1, v),
                        color=CUT_COLOR, stroke_width=3)
            new = (x0, x1, v, y1) if keep == "hi" else (x0, x1, y0, v)
        else:
            line = Line(self.axes.c2p(v, y0), self.axes.c2p(v, y1),
                        color=CUT_COLOR, stroke_width=3)
            new = (v, x1, y0, y1) if keep == "hi" else (x0, v, y0, y1)
        new_rect = self.region_rect(*new, GOLD)
        dim = [d.animate.set_opacity(0.18)
               for d, p in zip(self.dots, self.pts)
               if inside(self.cell, p) and not inside(new, p)]
        anims = [Create(line), ReplacementTransform(self.cell_rect, new_rect),
                 *dim]
        self.cut_lines.append(line)
        self.cell, self.cell_rect = new, new_rect
        return anims

    def reset_cuts(self):
        self.play(*[FadeOut(l) for l in self.cut_lines],
                  FadeOut(self.cell_rect),
                  *[d.animate.set_opacity(1) for d in self.dots])
        self.cut_lines = []
        self.cell = (0, 10, 0, 100)
        self.cell_rect = self.region_rect(*self.cell, GOLD, 0.0)
        self.add(self.cell_rect)

    def make_spine(self, keeps, x0, top=2.8, dy=0.34, dx=0.2):
        """A path through a (fully grown) tree: one internal node per cut,
        a small grey stub for the half that was cut away."""
        centers = [np.array([x0, top, 0.0])]
        stub_centers = []
        for keep in keeps:
            s = 1 if keep == "hi" else -1
            stub_centers.append(centers[-1] + np.array([-s * dx, -dy, 0]))
            centers.append(centers[-1] + np.array([s * dx, -dy, 0]))
        nodes = [Circle(radius=0.11, stroke_color=GREY_B, stroke_width=2,
                        fill_color=BG_COLOR, fill_opacity=1).move_to(c)
                 for c in centers[:-1]]
        nodes.append(Square(0.22, stroke_color=GREY_B, stroke_width=2,
                            fill_color=BG_COLOR, fill_opacity=1)
                     .move_to(centers[-1]))
        main_edges = [Line(centers[i], centers[i + 1], color=GREY_B,
                           stroke_width=2) for i in range(len(keeps))]
        stub_edges = [Line(centers[i], stub_centers[i], color=GREY_B,
                           stroke_width=1.5) for i in range(len(keeps))]
        stubs = [Square(0.16, stroke_color=GREY, stroke_width=1.5).move_to(c)
                 for c in stub_centers]
        return dict(
            nodes=nodes, main_edges=main_edges, bottom=centers[-1],
            group=VGroup(*stub_edges, *main_edges, *stubs, *nodes))

    def h_text(self, n, pos, color=WHITE):
        return Text(f"h(x) = {n}", font_size=28, color=color).move_to(pos)

    def run_path(self, path, x0, target, color, speeds):
        """Cut on the graph and light up the tree node, in parallel."""
        keeps = [k for _, _, k in path]
        spine = self.make_spine(keeps, x0)
        label_pos = spine["bottom"] + DOWN * 0.55
        h_label = self.h_text(0, label_pos)
        self.play(FadeIn(spine["group"]), FadeIn(h_label))
        for i, (axis, v, keep) in enumerate(path):
            extra = [spine["nodes"][i].animate.set_fill(CUT_COLOR, 1),
                     spine["main_edges"][i].animate.set_color(CUT_COLOR),
                     Transform(h_label, self.h_text(i + 1, label_pos))]
            if i == len(path) - 1:
                extra.append(spine["nodes"][-1].animate.set_fill(color, 1))
            self.play(*self.cut_anims(axis, v, keep), *extra,
                      run_time=speeds(i))
        self.play(target.animate.set_color(color).scale(1.6), run_time=0.5)
        self.play(Flash(target, color=color, flash_radius=0.35),
                  Indicate(h_label, color=color))
        return h_label

    # ------------------------------------------------------------------
    # initial state = end of chapter 3: graph on the left
    # ------------------------------------------------------------------
    def build_scene(self):
        axes, xl, yl = make_axes()
        self.pts = (normal_points() + HIGH_SCORERS_LOW_HOURS
                    + LOW_SCORERS_HIGH_HOURS)
        self.dots = VGroup(*[
            Dot(axes.c2p(*p), radius=DOT_RADIUS, color=NORMAL_COLOR)
            for p in self.pts])
        self.axes = axes
        plot = VGroup(axes, xl, yl, self.dots)
        plot.scale(0.62).to_edge(LEFT, buff=0.4)
        self.plot = plot
        self.cut_lines = []
        self.cell = (0, 10, 0, 100)
        self.cell_rect = self.region_rect(*self.cell, GOLD, 0.0)

    # ------------------------------------------------------------------
    # Scene 1: path length h(x) = number of cuts = depth in the tree
    # ------------------------------------------------------------------
    def scene1_path_length(self):
        self.next_section("scene1_path_length")
        with self.narration(
            "We can measure the number of cuts to isolate a student by "
            "traversing through the Isolation Tree", 10
        ):
            self.play(FadeIn(self.plot), run_time=1.2)
            self.add(self.cell_rect)
            # anomaly: 3 cuts
            anom_label = self.run_path(
                ANOMALY_PATH, 2.4, self.dots[ANOM_TARGET], ANOMALY_COLOR,
                speeds=lambda i: 1.1)
            self.reset_cuts()
            # normal student: 10 cuts
            self.run_path(
                NORMAL_PATH, 5.2, self.dots[NORMAL_TARGET], CUT_COLOR,
                speeds=lambda i: 0.8 if i < 3 else 0.45)

        with self.narration(
            "Then, students with the shorter path length h(x) "
            "is more anomalous", 10
        ):
            more = Text("more anomalous", font_size=24, color=ANOMALY_COLOR)
            more.next_to(anom_label, DOWN, buff=0.2)
            self.play(Indicate(anom_label, color=ANOMALY_COLOR,
                               scale_factor=1.3), FadeIn(more))
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 2: the height limit
    # ------------------------------------------------------------------
    def scene2_height_limit(self):
        self.next_section("scene2_height_limit")
        sizes = leaf_sizes(self.pts)
        self.tree = make_tree(cx=0, top=2.8, sizes=sizes)
        t = self.tree

        with self.narration(
            "However, what makes Isolation Tree so efficient is that", 10
        ):
            old = [m for m in self.mobjects if m is not self._subtitle]
            self.play(FadeOut(*old), FadeIn(t["group"]), run_time=1.5)

        with self.narration(
            "it does not isolate every single student, "
            "but only up to a height limit", 10
        ):
            brace = Brace(VGroup(t["root"], t["leaves"][0]), LEFT, buff=0.15)
            l_label = tex_or_text(r"l = 2", "l = 2", color=YELLOW)
            l_label.next_to(brace, LEFT, buff=0.2)
            self.play(GrowFromCenter(brace), Write(l_label))
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 3: estimate the path length of the unbuilt subtree
    # ------------------------------------------------------------------
    def scene3_unbuilt_subtrees(self):
        self.next_section("scene3_unbuilt")
        t = self.tree
        sizes = leaf_sizes(self.pts)

        # --- mystery, unbuilt expansion below one leaf --------------------
        leaf = t["leaves"][3]
        ghosts, gedges, qmarks = [], [], []
        for dx in (-0.55, 0.55):
            c = leaf.get_center() + np.array([dx, -1.3, 0])
            sq = DashedVMobject(
                Square(0.5, stroke_color=GREY, stroke_width=2).move_to(c))
            gedges.append(DashedLine(leaf.get_bottom(), c + UP * 0.25,
                                     color=GREY, stroke_width=2))
            qmarks.append(Text("?", font_size=26, color=GREY_B).move_to(c))
            ghosts.append(sq)

        with self.narration(
            "This means we need to estimate the path length "
            "of unbuilt subtrees", 10
        ):
            self.play(*[Create(e) for e in gedges],
                      *[Create(g) for g in ghosts],
                      *[Write(q) for q in qmarks], run_time=1.8)
            self.wait(0.5)

        # --- c(n) from Preiss ---------------------------------------------
        cn = tex_or_text(
            r"c(Size) = 2\left(\ln(Size-1) + \gamma\right) - \frac{2(Size-1)}{Size}",
            "c(Size) = 2(ln(Size − 1) + γ) − 2(Size − 1)/Size")
        cn.scale(0.9)
        if cn.width > 6.2:
            cn.scale_to_fit_width(6.2)
        cn.move_to([-3.0, -2.0, 0])
        legend = Text("Size: leaf node size      γ: Euler’s constant",
                      font_size=22, color=GREY_B)
        legend.next_to(cn, DOWN, buff=0.25).align_to(cn, LEFT)
        ref = ref_mobject(REF_PREISS)

        with self.narration(
            "We can borrow the average path length of a failed search "
            "in a Binary Search Tree", 10
        ):
            self.play(FadeIn(ref), Write(cn), run_time=2)
            self.play(FadeIn(legend),
                      *[Indicate(s, color=YELLOW) for s in t["size_labels"]])
            self.wait(0.5)

        # --- l(x) = h(x) + c(n) --------------------------------------------
        lx = tex_or_text(r"h(x) + c(Size)", "h(x) + c(Size)",
                         color=YELLOW)
        lx.scale(1.1).move_to([0, -2.1, 0])
        small = VGroup(cn, legend)

        with self.narration(
            "Thus, the estimated path length is h(x) + c(Size)", 10
        ):
            self.play(
                *[FadeOut(m) for m in (*ghosts, *gedges, *qmarks, ref)],
                small.animate.scale(0.6).to_corner(UR, buff=0.4),
                run_time=1.2)
            self.play(Write(lx))
            # example: every leaf has h = 2, so l = 2 + c(leaf size)
            vals = []
            for leaf, n in zip(t["leaves"], sizes):
                v = 2 + c_of_n(n)
                color = ANOMALY_COLOR if v < 4 else WHITE
                vals.append(Text(f"l = {v:.2f}", font_size=22, color=color)
                            .next_to(leaf, DOWN, buff=0.15))
            self.play(LaggedStart(*[Write(v) for v in vals], lag_ratio=0.3),
                      run_time=2)
            self.wait(1.5)