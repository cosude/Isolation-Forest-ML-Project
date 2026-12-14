"""Chapter 5 - Isolation Forest (many trees on small subsets -> average l(x)).

Preview:  manim -pql ch5_isolation_forest.py Ch5IsolationForest
Final:    manim -qh  ch5_isolation_forest.py Ch5IsolationForest

The forest is REAL: common/forest.py builds 4 trees on random subsets of 8
students (height limit 3 = log2(8)), and every number shown in the video
(path lengths, averages, ranking) is computed from those trees. The seed in
forest.py was picked so the 7 anomalies come out on top with a visible gap.
"""
import numpy as np
from manim import *

from common.forest import (
    MAX_DEPTH, PSI, all_points, build_forest, c_of_n, scores, trace,
)
from common.forest_anim import (
    level_items, make_mini, make_tree_mobs, mini_cut_line,
)
from common.math_text import tex_or_text
from common.narrated import NarratedScene
from common.plot import make_axes
from common.style import (
    ANOMALY_COLOR, BG_COLOR, DOT_RADIUS, HOURS_COLOR, NORMAL_COLOR,
    SCORE_COLOR,
)

CUT_COLOR = YELLOW
TREE_COLORS = [TEAL_C, ORANGE, PURPLE_B, GREEN_C]
ROW_X = [-5.25, -1.75, 1.75, 5.25]        # the 4 trees side by side
GRID = [(2.0, 1.85), (5.3, 1.85), (2.0, -0.9), (5.3, -0.9)]   # 2x2 on the right
ANOM_EXAMPLE = 28      # (0.7, 91)
NORMAL_EXAMPLE = 6     # (2.31, 27.8)


class Ch5IsolationForest(NarratedScene):
    def construct(self):
        self.title_card("Chapter 5", "Isolation Forest")
        self.setup_data()
        self.scene1_many_trees()
        self.scene2_subsets()
        self.scene3_plan_forest()
        self.scene4_build()
        self.scene5_scoring()
        self.scene6_table()
        self.clear_subtitle()
        self.play(FadeOut(*self.mobjects))

    # ------------------------------------------------------------------
    # data + graph helpers
    # ------------------------------------------------------------------
    def setup_data(self):
        self.pts = all_points()
        self.trees = build_forest()
        self.scores = scores(self.trees, self.pts)
        # student ids shuffled so anomalies are not simply "the last 7"
        self.sid = np.random.default_rng(2026).permutation(len(self.pts)) + 1

    def make_plot(self):
        """Fresh graph (grey dots) on the left, like in chapter 4."""
        axes, xl, yl = make_axes()
        self.dots = VGroup(*[
            Dot(axes.c2p(*p), radius=DOT_RADIUS, color=NORMAL_COLOR)
            for p in self.pts])
        self.plot = VGroup(axes, xl, yl, self.dots)
        self.plot.scale(0.62).to_edge(LEFT, buff=0.4)

    # ------------------------------------------------------------------
    # Scene 1: a forest is many trees
    # ------------------------------------------------------------------
    def scene1_many_trees(self):
        self.next_section("scene1_many_trees")
        big = make_tree_mobs(self.trees[0]["root"], 1.2, (0, 1.5, 0))
        xs = [-5.2, -2.6, 0.0, 5.2]
        self.variants = [
            make_tree_mobs(self.trees[i]["root"], 0.55, (xs[i], 1.3, 0))
            for i in range(4)]

        with self.narration(
            "As the name suggests, an Isolation Forest is simply "
            "many Isolation Trees", 10
        ):
            self.play(FadeIn(big["group"]))
            clones = [big["group"].copy() for _ in range(3)]
            self.add(*clones)
            self.wait(0.3)
            self.play(
                ReplacementTransform(big["group"], self.variants[0]["group"]),
                *[ReplacementTransform(c, self.variants[i + 1]["group"])
                  for i, c in enumerate(clones)],
                run_time=2)
            # the 4th variant sits after the "..."
            self.dots_txt = Text("···", font_size=48, color=GREY_B)
            self.dots_txt.move_to([2.6, 1.3, 0])
            self.brace = Brace(
                VGroup(self.variants[0]["group"], self.variants[3]["group"]),
                DOWN, buff=0.3)
            self.t_label = tex_or_text("t", "t", color=YELLOW)
            self.t_label.scale(1.3).next_to(self.brace, DOWN, buff=0.15)
            self.play(Write(self.dots_txt), GrowFromCenter(self.brace),
                      Write(self.t_label))
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 2: each tree only needs a small subset
    # ------------------------------------------------------------------
    def scene2_subsets(self):
        self.next_section("scene2_subsets")
        v = self.variants
        self.tree_right = make_tree_mobs(
            self.trees[0]["root"], 1.1, (3.9, 1.8, 0))
        self.make_plot()

        with self.narration(
            "Now, each tree of the Isolation Forest need not keep track "
            "of all students", 10
        ):
            self.play(
                *[FadeOut(v[i]["group"]) for i in (1, 2, 3)],
                FadeOut(self.dots_txt), FadeOut(self.brace),
                FadeOut(self.t_label),
                ReplacementTransform(v[0]["group"],
                                     self.tree_right["group"]),
                FadeIn(self.plot), run_time=1.8)
            self.play(LaggedStart(
                *[Indicate(d, color=YELLOW, scale_factor=1.6)
                  for d in self.dots], lag_ratio=0.03), run_time=2.5)

        with self.narration("but rather a much smaller subset of them", 10):
            sub = set(self.trees[0]["subset"])
            self.play(
                *[d.animate.set_opacity(0.15)
                  for i, d in enumerate(self.dots) if i not in sub],
                *[d.animate.set_color(TREE_COLORS[0]).scale(1.5)
                  for i, d in enumerate(self.dots) if i in sub])
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 3: plan the forest (4 trees x 8 students)
    # ------------------------------------------------------------------
    def scene3_plan_forest(self):
        self.next_section("scene3_plan")
        self.row = [
            make_tree_mobs(t["root"], 1.0, (ROW_X[i], 3.0, 0))
            for i, t in enumerate(self.trees)]
        self.mini_mobs = []     # everything to fade out in scene 5
        self.minis = []

        with self.narration("Let’s build an Isolation Forest with four trees", 10):
            self.play(FadeOut(self.plot), FadeOut(self.tree_right["group"]))
            roots = [r["mob"][r["root"]["id"]] for r in self.row]
            self.play(LaggedStart(*[FadeIn(r) for r in roots],
                                  lag_ratio=0.25), run_time=1.5)

        with self.narration(
            f"Each tree corresponds to {self._word(PSI)} students", 10
        ):
            anims = []
            for i, t in enumerate(self.trees):
                ax, dots = make_mini([ROW_X[i], -1.9, 0], t["subset"],
                                     TREE_COLORS[i], self.pts)
                lab = Text(f"{PSI} students", font_size=20,
                           color=TREE_COLORS[i]).next_to(ax, UP, buff=0.12)
                self.minis.append((ax, dots))
                self.mini_mobs += [ax, dots, lab]
                anims += [Create(ax), FadeIn(dots), FadeIn(lab)]
            self.play(*anims, run_time=1.8)
            self.wait(0.8)

    @staticmethod
    def _word(n):
        return {4: "four", 8: "eight"}.get(n, str(n))

    # ------------------------------------------------------------------
    # Scene 4: build all trees in parallel, level by level (silent)
    # ------------------------------------------------------------------
    def scene4_build(self):
        self.next_section("scene4_build")
        self.clear_subtitle()
        for d in range(MAX_DEPTH):
            anims = []
            for i, tr in enumerate(self.row):
                ax = self.minis[i][0]
                for n in tr["nodes"]:
                    if n["depth"] == d and not n["leaf"]:
                        line = mini_cut_line(ax, n)
                        self.mini_mobs.append(line)
                        anims.append(Create(line))
                for it in level_items(tr, d + 1):
                    anims.append(Create(it) if isinstance(it, Line)
                                 else FadeIn(it))
            self.play(*anims, run_time=1.8)
            self.wait(0.4)
        self.wait(0.8)

    # ------------------------------------------------------------------
    # Scene 5: score = average estimated path length
    # ------------------------------------------------------------------
    def scene5_scoring(self):
        self.next_section("scene5_scoring")
        self.make_plot()
        self.grid = []
        self.cur_labels, self.avg_labels = [], []

        with self.narration("After constructing the Isolation Forest,", 10):
            anims = []
            for i, tr in enumerate(self.row):
                new = make_tree_mobs(tr["root"], 0.85, (0, 0, 0))
                new["group"].move_to([*GRID[i], 0])
                self.grid.append(new)
                anims.append(ReplacementTransform(tr["group"], new["group"]))
            self.play(*anims, *[FadeOut(m) for m in self.mini_mobs],
                      FadeIn(self.plot), run_time=2)

        with self.narration(
            "we can calculate the anomaly score for all students by taking "
            "the average of the estimated path lengths", 10
        ):
            labels = self.trace_point(ANOM_EXAMPLE, ANOMALY_COLOR)
            self.wait(0.8)
            self.clear_trace(labels)
            self.trace_point(NORMAL_EXAMPLE, CUT_COLOR)
            self.wait(1.2)

    def trace_point(self, idx, color):
        p, dot = self.pts[idx], self.dots[idx]
        paths = [trace(t["root"], p) for t in self.trees]
        self.play(dot.animate.set_color(color).scale(1.8), run_time=0.5)
        for s in range(max(len(x) for x in paths)):
            anims = []
            for g, path in zip(self.grid, paths):
                if s < len(path):
                    nid = path[s]["id"]
                    anims.append(g["mob"][nid].animate.set_fill(color, 1))
                    if nid in g["edge"]:
                        anims.append(g["edge"][nid].animate.set_color(color))
            self.play(*anims, run_time=0.6)
        labels, vals = [], []
        for g, path in zip(self.grid, paths):
            leaf = path[-1]
            v = leaf["depth"] + c_of_n(leaf["size"])
            vals.append(v)
            labels.append(Text(f"{v:.2f}", font_size=20, color=color)
                          .next_to(g["mob"][leaf["id"]], DOWN, buff=0.12))
        self.play(*[Write(l) for l in labels])
        avg = Text(f"avg {np.mean(vals):.2f}", font_size=22, color=color)
        avg.next_to(dot, RIGHT, buff=0.15)
        self.play(FadeIn(avg))
        self.cur_labels = labels
        self.avg_labels.append(avg)
        return labels

    def clear_trace(self, labels):
        self.cur_labels = []
        anims = [FadeOut(*labels)]
        for g in self.grid:
            anims += [m.animate.set_fill(BG_COLOR, 1) for m in g["mob"].values()]
            anims += [e.animate.set_color(GREY_B) for e in g["edge"].values()]
        self.play(*anims, run_time=0.8)

    # ------------------------------------------------------------------
    # Scene 6: table on the right, graph stays on the left
    # ------------------------------------------------------------------
    def scene6_table(self):
        self.next_section("scene6_table")
        self.clear_subtitle()
        s, pts = self.scores, self.pts
        order = np.argsort(s, kind="stable")
        top = [int(i) for i in order[:12]]            # rows we show
        vals = [float(s[i]) for i in top]
        cut_rank = int(np.argmax(np.diff(vals))) + 1  # first "normal" row (7)
        by_id = sorted(top, key=lambda i: int(self.sid[i]))
        gdot = lambda i: self.dots[i]                 # the point on the graph

        row_y = lambda r: 2.45 - 0.42 * r
        X_DOT, X_ID, X_H, X_S, X_AVG = 0.4, 1.6, 2.95, 3.95, 5.1
        RECT_W, RECT_X = 6.1, 2.95

        header = VGroup(
            Text("Student", font_size=20).move_to([X_ID, 3.1, 0]),
            Text("Hours", font_size=20, color=HOURS_COLOR).move_to([X_H, 3.1, 0]),
            Text("Score", font_size=20, color=SCORE_COLOR).move_to([X_S, 3.1, 0]),
            Text("Anomaly Score", font_size=15).move_to([X_AVG, 3.1, 0]),
            Line([0.0, 2.8, 0], [6.0, 2.8, 0], color=GREY_B, stroke_width=2),
        )
        more = Text("...", font_size=28, color=GREY_B).move_to(
            [RECT_X, row_y(12), 0])

        rows = {}
        for r, i in enumerate(by_id):
            y = row_y(r)
            texts = VGroup(
                Text(f"Student {int(self.sid[i])}", font_size=20).move_to([X_ID, y, 0]),
                Text(f"{pts[i][0]:.1f}", font_size=20).move_to([X_H, y, 0]),
                Text(f"{pts[i][1]:.0f}", font_size=20).move_to([X_S, y, 0]),
                Text(f"{s[i]:.2f}", font_size=20).move_to([X_AVG, y, 0]),
            )
            rows[i] = dict(texts=texts, y=y, target=np.array([X_DOT, y, 0]),
                           dot=gdot(i).copy())

        # --- trees out; points of the graph become table rows ------------
        self.play(
            *[FadeOut(g["group"]) for g in self.grid],
            *([FadeOut(*self.cur_labels)] if self.cur_labels else []),
            *[FadeOut(a) for a in self.avg_labels],
            gdot(ANOM_EXAMPLE).animate.set_color(NORMAL_COLOR).scale(1 / 1.8),
            gdot(NORMAL_EXAMPLE).animate.set_color(NORMAL_COLOR).scale(1 / 1.8),
            run_time=1.2)
        self.play(Write(header), FadeIn(more))
        # the 12 points we will show flash on the graph, then a copy of each
        # flies to its row (the graph keeps all 35 points)
        self.play(*[Indicate(gdot(i), color=YELLOW, scale_factor=1.8)
                    for i in top], run_time=1.0)
        self.add(*[rows[i]["dot"] for i in by_id])
        self.play(
            *[rows[i]["dot"].animate.move_to(rows[i]["target"]).scale(1.3)
              for i in by_id],
            run_time=2)
        self.play(*[Write(rows[i]["texts"]) for i in by_id])
        self.wait(0.6)

        def rect(rank, color):
            r = Rectangle(width=RECT_W, height=0.4, stroke_width=0,
                          fill_color=color, fill_opacity=0.28)
            return r.move_to([RECT_X, row_y(rank), 0])

        def mark_red(rank):
            """Row + the same student on the graph, in parallel."""
            i = top[rank]
            return [rows[i]["dot"].animate.set_color(ANOMALY_COLOR),
                    gdot(i).animate.set_color(ANOMALY_COLOR).scale(1.4)]

        # --- sort ascending ---------------------------------------------
        with self.narration(
            "Then, we sort the students by their anomaly score "
            "in ascending order."
        ):
            anims = []
            for rank, i in enumerate(top):
                dy = row_y(rank) - rows[i]["y"]
                anims += [rows[i]["dot"].animate.shift(UP * dy),
                          rows[i]["texts"].animate.shift(UP * dy)]
                rows[i]["y"] = row_y(rank)
            self.play(*anims, run_time=2.5)

        # --- top 5 ------------------------------------------------------
        marks = {}
        with self.narration("We can mark the top 5 students as anomalies", 10):
            anims = []
            for rank in range(5):
                marks[rank] = rect(rank, ANOMALY_COLOR)
                anims += [FadeIn(marks[rank]), *mark_red(rank)]
            self.play(LaggedStart(*anims, lag_ratio=0.08), run_time=1.8)

        # --- keep marking until the gap is significant ------------------------
        with self.narration(
            "Or, we can keep marking until the difference between "
            "two students is significant", 10
        ):
            for k in range(5, cut_rank + 1):
                d = vals[k] - vals[k - 1]
                y_mid = (row_y(k - 1) + row_y(k)) / 2
                lab = Text(f"Δ = {d:.2f}", font_size=20, color=CUT_COLOR)
                lab.move_to([6.5, y_mid, 0])
                self.play(FadeIn(lab),
                          Indicate(gdot(top[k]), color=CUT_COLOR,
                                   scale_factor=2), run_time=0.7)
                if k < cut_rank:                       # small gap: keep marking
                    marks[k] = rect(k, ANOMALY_COLOR)
                    self.play(FadeIn(marks[k]), *mark_red(k), run_time=0.6)
                    self.play(FadeOut(lab), run_time=0.3)
                else:                                  # big gap: stop here
                    cut = Line([0.0, y_mid, 0], [6.0, y_mid, 0],
                               color=CUT_COLOR, stroke_width=3)
                    self.play(Create(cut), Indicate(lab, color=CUT_COLOR,
                                                    scale_factor=1.3))
            self.wait(0.8)

        # --- the rest is normal (rows AND all other points on the graph) -----
        with self.narration("And the remaining students are normal", 10):
            red = set(top[:cut_rank])
            anims = []
            for rank in range(cut_rank, len(top)):
                anims += [FadeIn(rect(rank, GREEN_C)),
                          rows[top[rank]]["dot"].animate.set_color(GREEN_C)]
            anims += [gdot(i).animate.set_color(GREEN_C)
                      for i in range(len(pts)) if i not in red]
            self.play(*anims, run_time=2)
            self.wait(2)