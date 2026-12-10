"""Chapter 6 - Why is Isolation Forest efficient?

Preview:  manim -pql ch6_efficiency.py Ch6Efficiency
Final:    manim -qh  ch6_efficiency.py Ch6Efficiency

Claims shown here follow the paper (Liu, Ting, Zhou, 2008): linear time with a
small constant, low memory, no distance computations, and defaults of
t = 100 trees with psi = 256 samples each. The growth chart in scene 1 is
illustrative (it is labelled as such); the convergence chart in scene 5 is
computed from our toy forest.
"""
import numpy as np
from manim import *

from common.forest import all_points, build_forest, path_estimate, trace
from common.math_text import tex_or_text
from common.narrated import NarratedScene
from common.references import REF_ISOLATION_FOREST, ref_mobject
from common.style import ANOMALY_COLOR, BG_COLOR, NORMAL_COLOR
from common.forest_anim import make_tree_mobs

ITREE_COLOR = TEAL_C
PAIRWISE_COLOR = ORANGE

class Ch6Efficiency(NarratedScene):
    def construct(self):
        self.pts = all_points()
        self.forest = build_forest()
        self.title_card("Chapter 6", "Why is it efficient?")
        self.scene1_growth()
        self.wipe()
        self.scene2_training_cost()
        self.wipe()
        self.scene3_scoring_cost()
        self.wipe()
        self.scene4_memory()
        self.wipe()
        self.scene5_convergence()
        self.wipe()
        self.scene6_summary()
        self.clear_subtitle()
        self.play(FadeOut(*self.mobjects))

    def wipe(self):
        old = [m for m in self.mobjects if m is not self._subtitle]
        if old:
            self.play(FadeOut(*old), run_time=0.8)

    # ------------------------------------------------------------------
    # Scene 1: n^2 versus linear
    # ------------------------------------------------------------------
    def scene1_growth(self):
        self.next_section("scene1_growth")
        ax = Axes(
            x_range=[0, 10, 1], y_range=[0, 100, 10],
            x_length=8.5, y_length=4.4, tips=False,
            axis_config={"include_numbers": False, "include_ticks": False,
                         "stroke_color": GREY_B},
        ).move_to([0, 0.4, 0])
        x_label = Text("number of students  n", font_size=24)
        x_label.next_to(ax.x_axis, DOWN, buff=0.25)
        y_label = Text("computation", font_size=24)
        y_label.next_to(ax.y_axis, LEFT, buff=0.3).shift(UP * 1.5)
        note = Text("illustrative growth, not measured", font_size=18,
                    color=GREY_B).move_to([-4.6, -2.75, 0])

        quad = ax.plot(lambda x: x ** 2, x_range=[0, 10],
                       color=PAIRWISE_COLOR, stroke_width=5)
        lin = ax.plot(lambda x: 3 * x, x_range=[0, 10],
                      color=ITREE_COLOR, stroke_width=5)
        quad_lab = Text("compare every pair  ≈ n²", font_size=22,
                        color=PAIRWISE_COLOR).move_to(ax.c2p(3.3, 68))
        lin_lab = Text("Isolation Forest: linear in n", font_size=22,
                       color=ITREE_COLOR).move_to(ax.c2p(7.6, 9))
        ref = ref_mobject(REF_ISOLATION_FOREST)

        with self.narration(
            "Isolation Forest is not only intuitive, it is also efficient", 10
        ):
            self.play(Create(ax), FadeIn(x_label), FadeIn(y_label),
                      FadeIn(note), run_time=2)

        with self.narration(
            "Methods that compare every pair of students need about n² "
            "computations,", 10
        ):
            self.play(Create(quad), FadeIn(quad_lab), run_time=2.5)

        with self.narration(
            "whereas Isolation Forest grows linearly, with a small constant", 10
        ):
            self.play(Create(lin), FadeIn(lin_lab), FadeIn(ref), run_time=2.5)
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 2: training cost = t * psi * log(psi), independent of n
    # ------------------------------------------------------------------
    def scene2_training_cost(self):
        self.next_section("scene2_training")
        rng = np.random.default_rng(1)
        N = 220
        xs = rng.uniform(-6.4, -2.8, N)
        ys = 0.6 + 0.35 * (xs + 4.6) + rng.normal(0, 0.3, N)
        cloud = VGroup(*[Dot([x, y, 0], radius=0.035, color=NORMAL_COLOR)
                         for x, y in zip(xs, ys)])
        n_label = Text("n students", font_size=24)
        n_label.next_to(cloud, UP, buff=0.35)

        idx = rng.choice(N, 8, replace=False)
        grid_pos = [np.array([-1.0 + 0.4 * (k % 4), 0.8 - 0.4 * (k // 4), 0])
                    for k in range(8)]
        psi_group = VGroup(*[Dot(p, radius=0.07) for p in grid_pos])
        psi_label = Text("ψ students", font_size=24, color=ITREE_COLOR)
        psi_label.next_to(psi_group, DOWN, buff=0.3)

        tree = make_tree_mobs(self.forest[0]["root"], 1.0, (3.6, 2.4, 0))
        brace = Brace(tree["group"], RIGHT, buff=0.2)
        height_lab = tex_or_text(r"\log_2 \psi", "log2 ψ", color=YELLOW)
        height_lab.next_to(brace, RIGHT, buff=0.15)

        f1 = tex_or_text(r"O(\psi \log \psi)", "O(ψ log ψ)", color=YELLOW)
        f2 = tex_or_text(r"O(t\,\psi \log \psi)", "O(t ψ log ψ)", color=YELLOW)
        cost_lab = Text("training cost", font_size=22, color=GREY_B)
        cost_pos = np.array([2.4, -1.7, 0])

        with self.narration(
            "As mentioned, a tree only looks at a small subset of ψ students, "
            "regardless of how large the dataset is", 10
        ):
            self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in cloud],
                                  lag_ratio=0.01), FadeIn(n_label),
                      run_time=2.5)
            self.play(*[cloud[int(i)].animate.set_color(ITREE_COLOR).scale(2.2)
                        for i in idx], run_time=0.8)
            copies = [cloud[int(i)].copy() for i in idx]   # teal, enlarged
            self.add(*copies)
            self.play(*[c.animate.move_to(p) for c, p in zip(copies, grid_pos)],
                      FadeIn(psi_label), run_time=1.8)

        with self.narration("It stops growing at a height of about log2 ψ", 10):
            self.play(LaggedStart(*[FadeIn(m) for m in tree["all"]],
                                  lag_ratio=0.04), run_time=2)
            self.play(GrowFromCenter(brace), Write(height_lab))

        with self.narration("So building one tree costs about ψlogψ", 10):
            cost_lab.move_to(cost_pos + LEFT * 1.9)
            f1.move_to(cost_pos + RIGHT * 0.9)
            self.play(FadeIn(cost_lab), Write(f1))

        with self.narration(
            "Thus, t trees cost tψlogψ. The data size n does not even appear", 10
        ):
            f2.move_to(f1)
            self.play(ReplacementTransform(f1, f2))
            self.play(Indicate(n_label, color=ANOMALY_COLOR, scale_factor=1.3))
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 3: scoring cost = n * t * log(psi)
    # ------------------------------------------------------------------
    def scene3_scoring_cost(self):
        self.next_section("scene3_scoring")
        xs = [-4.2, 0.0, 4.2]
        trees = [make_tree_mobs(self.forest[i]["root"], 0.9, (x, 2.3, 0))
                 for i, x in enumerate(xs)]
        names = ["tree 1", "tree 2", "tree t"]
        name_mobs = [Text(nm, font_size=22, color=GREY_B).move_to([x, -0.15, 0])
                     for nm, x in zip(names, xs)]
        student = Dot([0, 3.5, 0], radius=0.1, color=YELLOW)
        student_lab = Text("a student", font_size=22, color=YELLOW)
        student_lab.next_to(student, RIGHT, buff=0.2)
        paths = [trace(self.forest[i]["root"], self.pts[28]) for i in range(3)]

        with self.narration(
            "To score a student, we traverse each of the t trees,", 10
        ):
            self.play(*[LaggedStart(*[FadeIn(m) for m in t["all"]],
                                    lag_ratio=0.03) for t in trees],
                      *[FadeIn(n) for n in name_mobs],
                      FadeIn(student), FadeIn(student_lab), run_time=2)
            clones = [student.copy() for _ in trees]
            self.add(*clones)
            self.play(*[c.animate.move_to(t["mob"][pa[0]["id"]].get_center())
                        for c, t, pa in zip(clones, trees, paths)], run_time=1)
            for lvl in range(1, 4):
                anims = []
                for c, t, pa in zip(clones, trees, paths):
                    if lvl < len(pa):
                        nid = pa[lvl]["id"]
                        anims += [c.animate.move_to(t["mob"][nid].get_center()),
                                  t["edge"][nid].animate.set_color(YELLOW)]
                if anims:
                    self.play(*anims, run_time=0.7)

        steps = Text("at most log ψ steps per tree", font_size=22,
                     color=GREY_B).move_to([0, -0.85, 0])
        lab1 = Text("one student", font_size=24, color=GREY_B)
        f1 = tex_or_text(r"O(t \log \psi)", "O(t log ψ)", color=YELLOW)
        row1 = VGroup(lab1, f1).arrange(RIGHT, buff=0.4).move_to([0, -1.9, 0])
        with self.narration("which takes at most logψ steps per tree", 10):
            self.play(FadeIn(steps), FadeIn(lab1), Write(f1))

        lab2 = Text("n students", font_size=24, color=GREY_B)
        f2 = tex_or_text(r"O(n\,t \log \psi)", "O(n t log ψ)", color=YELLOW)
        row2 = VGroup(lab2, f2).arrange(RIGHT, buff=0.4).move_to([0, -1.9, 0])
        with self.narration("Thus, scoring n students costs about ntlog ψ, which is "
                            "linear in n", 10):
            self.play(ReplacementTransform(lab1, lab2),
                      ReplacementTransform(f1, f2))
            self.play(Indicate(lab2, color=ANOMALY_COLOR, scale_factor=1.3))
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 4: memory and no distances
    # ------------------------------------------------------------------
    def scene4_memory(self):
        self.next_section("scene4_memory")
        tree = make_tree_mobs(self.forest[0]["root"], 1.2, (0, 2.4, 0))
        root = tree["mob"][self.forest[0]["root"]["id"]]
        leaf_node = [n for n in tree["nodes"] if n["leaf"]][-1]
        leaf = tree["mob"][leaf_node["id"]]
        cut_lab = Text("attribute + split value", font_size=24, color=YELLOW)
        cut_lab.move_to([-4.3, 2.4, 0])
        cut_arrow = Arrow(cut_lab.get_right(), root.get_left(), buff=0.15,
                          color=YELLOW, stroke_width=3)
        size_lab = Text("leaf size", font_size=24, color=YELLOW)
        size_lab.move_to(leaf.get_center() + np.array([1.2, -1.0, 0]))
        size_arrow = Arrow(size_lab.get_top(), leaf.get_bottom(), buff=0.1,
                           color=YELLOW, stroke_width=3)

        mem_lab = Text("memory", font_size=24, color=GREY_B)
        mem_f = tex_or_text(r"O(t\,\psi)", "O(t ψ)", color=YELLOW)
        mem_row = VGroup(mem_lab, mem_f).arrange(RIGHT, buff=0.4)
        mem_row.move_to([-3.3, -1.9, 0])
        dist = Text("distance computations", font_size=28)
        dist.move_to([3.0, -1.9, 0])
        cross = Cross(dist, stroke_color=ANOMALY_COLOR, stroke_width=6)

        with self.narration(
            "Each tree only stores a split value for every cut, "
            "and a size for every leaf,", 10
        ):
            self.play(LaggedStart(*[FadeIn(m) for m in tree["all"]],
                                  lag_ratio=0.03), run_time=1.8)
            self.play(FadeIn(cut_lab), Create(cut_arrow))
            self.play(FadeIn(size_lab), Create(size_arrow))

        with self.narration("so memory is just about tψ,", 10):
            self.play(FadeIn(mem_lab), Write(mem_f))

        with self.narration("and no distances are ever computed", 10):
            self.play(FadeIn(dist))
            self.play(Create(cross))
            self.wait(1)

    # ------------------------------------------------------------------
    # Scene 5: how many trees? (real curves from the toy forest)
    # ------------------------------------------------------------------
    def scene5_convergence(self):
        self.next_section("scene5_convergence")
        pts = all_points()
        trees = build_forest(seed=3, n_trees=100)
        steps = np.arange(1, 101)
        anom = np.cumsum([path_estimate(t["root"], pts[28])
                          for t in trees]) / steps
        norm = np.cumsum([path_estimate(t["root"], pts[6])
                          for t in trees]) / steps

        ax = Axes(
            x_range=[0, 120, 20], y_range=[0, 6, 1],
            x_length=9, y_length=4.2, tips=False,
            axis_config={"include_numbers": False, "include_ticks": False,
                         "stroke_color": GREY_B},
        ).move_to([0, 0.2, 0])
        x_label = Text("number of trees  t", font_size=24)
        x_label.next_to(ax.x_axis, DOWN, buff=0.25)
        y_label = Text("avg path length", font_size=22)
        y_label.next_to(ax.y_axis, LEFT, buff=0.3).shift(UP * 1.0)
        caption = Text("toy example (ψ = 8)", font_size=18,
                       color=GREY_B).move_to([-5.2, -2.75, 0])

        def curve(vals, color):
            m = VMobject(stroke_color=color, stroke_width=4)
            m.set_points_as_corners(
                [ax.c2p(k + 1, float(v)) for k, v in enumerate(vals)])
            return m

        c_anom, c_norm = curve(anom, ANOMALY_COLOR), curve(norm, YELLOW)
        lab_anom = Text("anomaly", font_size=22, color=ANOMALY_COLOR)
        lab_anom.next_to(ax.c2p(100, float(anom[-1])), RIGHT, buff=0.15)
        lab_norm = Text("normal student", font_size=22, color=YELLOW)
        lab_norm.next_to(ax.c2p(100, float(norm[-1])), RIGHT, buff=0.15)

        v_line = DashedLine(ax.c2p(100, 0), ax.c2p(100, 6), color=GREY_B)
        v_lab = Text("t = 100, ψ = 256\n(paper’s default)", font_size=22,
                     color=ITREE_COLOR)
        v_lab.next_to(v_line, UP, buff=0.1)
        ref = ref_mobject(REF_ISOLATION_FOREST)

        with self.narration(
            "In practice, the average path length settles down quickly "
            "as we add trees,", 10
        ):
            self.play(Create(ax), FadeIn(x_label), FadeIn(y_label),
                      FadeIn(caption), run_time=1.5)
            self.play(Create(c_anom), Create(c_norm), run_time=4)
            self.play(FadeIn(lab_anom), FadeIn(lab_norm))

        with self.narration(
            "so we can simply use t = 100 trees of ψ = 256 students each as default", 10
        ):
            self.play(Create(v_line), FadeIn(v_lab), FadeIn(ref))
            self.wait(1.5)

    # ------------------------------------------------------------------
    # Scene 6: summary
    # ------------------------------------------------------------------
    def scene6_summary(self):
        self.next_section("scene6_summary")
        lines = VGroup(
            Text("Linear time", weight=BOLD, font_size=44, color=ITREE_COLOR),
            Text("Low memory", weight=BOLD, font_size=44, color=ITREE_COLOR),
            Text("No distance computations", weight=BOLD, font_size=44,
                 color=ITREE_COLOR),
        ).arrange(DOWN, buff=0.5).move_to([0, 0.2, 0])

        with self.narration(
            "Linear time, low memory, and no distance computations: "
            "that is why Isolation Forest scales to large datasets", 10
        ):
            self.play(LaggedStart(*[FadeIn(l, shift=UP * 0.2) for l in lines],
                                  lag_ratio=0.5), run_time=3)
            self.wait(3)