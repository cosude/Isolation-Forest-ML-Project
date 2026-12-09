"""Chapter 2 - How to detect anomalies? (clustering and its two drawbacks).

Preview:  manim -pql ch2_common_methods.py Ch2CommonMethods
Final:    manim -qh  ch2_common_methods.py Ch2CommonMethods

NOTE: points are Dot3D (spheres) so the same objects can be lifted into 3D
at the end. Dot3D is not a VMobject, so we group them with `Group`, not VGroup.
If rendering is slow, lower N_EXTRA.
"""
import numpy as np
from manim import *

from common.data import (
    HIGH_SCORERS_LOW_HOURS, LOW_SCORERS_HIGH_HOURS, assign, extra_points,
    normal_points, third_feature, two_clusters,
)
from common.narrated import NarratedScene
from common.plot import make_axes
from common.style import ANOMALY_COLOR, CLUSTER_COLORS, DOT_RADIUS, NORMAL_COLOR

N_EXTRA = 90


class Ch2CommonMethods(NarratedScene, ThreeDScene):
    def construct(self):
        self.title_card("Chapter 2", "How to detect anomalies?")
        self.scene1_clustering()
        self.scene2_mark_anomalies()
        self.scene3_drawbacks()
        self.clear_subtitle()
        self.play(FadeOut(*self.mobjects))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def dot(self, p, color=NORMAL_COLOR, res=(8, 8)):
        return Dot3D(self.axes.c2p(*p), radius=DOT_RADIUS, color=color,
                     resolution=res)

    @staticmethod
    def cluster_region(dots, color):
        """Soft ellipse around a cluster (PCA of the dots' screen positions)."""
        pts = np.array([d.get_center()[:2] for d in dots])
        mean, cov = pts.mean(axis=0), np.cov(pts.T)
        vals, vecs = np.linalg.eigh(cov)          # ascending eigenvalues
        major = vecs[:, 1]
        e = Ellipse(
            width=2 * 2.0 * np.sqrt(vals[1]) + 0.5,
            height=max(2 * 2.0 * np.sqrt(vals[0]), 0.7),
            color=color, stroke_width=3, fill_opacity=0.10,
        )
        e.rotate(np.arctan2(major[1], major[0]))
        e.move_to([mean[0], mean[1], 0])
        return e

    def tag(self, text):
        t = Text(text, font_size=36, weight=BOLD).to_edge(UP, buff=0.5)
        self.add_fixed_in_frame_mobjects(t)
        self.remove(t)          # added to the scene by the FadeIn below
        return t

    # ------------------------------------------------------------------
    # Scene 1: clustering = students close to each other form a cluster
    # ------------------------------------------------------------------
    def scene1_clustering(self):
        self.next_section("scene1_clustering")
        self.axes, self.x_label, self.y_label = make_axes()

        self.normal_pts = normal_points()
        self.labels, self.cents = two_clusters(self.normal_pts)

        self.normal_dots = Group(*[self.dot(p) for p in self.normal_pts])
        self.high_dots = Group(*[self.dot(p) for p in HIGH_SCORERS_LOW_HOURS])
        self.low_dots = Group(*[self.dot(p) for p in LOW_SCORERS_HIGH_HOURS])
        self.anom_dots = Group(*self.high_dots, *self.low_dots)

        with self.narration("A common way to detect anomalies is clustering", 10):
            self.play(
                Create(self.axes), FadeIn(self.x_label), FadeIn(self.y_label),
                LaggedStart(
                    *[FadeIn(d, scale=0.3)
                      for d in (*self.normal_dots, *self.anom_dots)],
                    lag_ratio=0.03),
                run_time=2.5,
            )

        with self.narration(
            "Students who are close to each other form a cluster", 10
        ):
            self.play(LaggedStart(
                *[d.animate.set_color(CLUSTER_COLORS[l])
                  for d, l in zip(self.normal_dots, self.labels)],
                lag_ratio=0.05), run_time=2)
            self.clusters = [
                Group(*[d for d, l in zip(self.normal_dots, self.labels)
                        if l == k])
                for k in (0, 1)
            ]
            self.regions = [
                self.cluster_region(c, CLUSTER_COLORS[k])
                for k, c in enumerate(self.clusters)
            ]
            self.play(*[FadeIn(r) for r in self.regions])

    # ------------------------------------------------------------------
    # Scene 2: points outside every cluster are anomalies
    # ------------------------------------------------------------------
    def scene2_mark_anomalies(self):
        self.next_section("scene2_mark")
        with self.narration(
            "and students not belonging to any clusters are marked as anomalies", 10
        ):
            self.play(
                *[d.animate.set_color(ANOMALY_COLOR).scale(1.4)
                  for d in self.anom_dots],
                run_time=1.2)
            self.play(LaggedStart(
                *[Indicate(d, color=ANOMALY_COLOR, scale_factor=1.8)
                  for d in self.anom_dots], lag_ratio=0.12))

    # ------------------------------------------------------------------
    # Scene 3: two drawbacks
    # ------------------------------------------------------------------
    def scene3_drawbacks(self):
        self.next_section("scene3_drawbacks")
        normals, anoms = self.normal_dots, self.anom_dots

        with self.narration(
            "However, there are two major drawbacks of this approach", 10
        ):
            self.wait(1)

        # --- Drawback 1: knows normal, not anomalous --------------------
        tag1 = self.tag("Drawback 1")
        with self.narration(
            "One is, it is excellent at knowing what normal students are", 10
        ):
            self.play(
                FadeIn(tag1),
                *[d.animate.set_opacity(0.2) for d in anoms],
            )
            self.play(
                LaggedStart(*[Indicate(r, scale_factor=1.05)
                              for r in self.regions], lag_ratio=0.3),
                LaggedStart(*[Indicate(d, scale_factor=1.6)
                              for d in normals], lag_ratio=0.03),
                run_time=2.5,
            )

        with self.narration("but not the anomalous ones", 10):
            self.play(
                *[FadeOut(r) for r in self.regions],
                *[d.animate.set_opacity(0.2) for d in normals],
                *[d.animate.set_opacity(1) for d in anoms],
            )
            self.play(LaggedStart(
                *[Indicate(d, color=ANOMALY_COLOR, scale_factor=1.8)
                  for d in anoms], lag_ratio=0.12))

        # --- Drawback 2: expensive --------------------------------------
        tag2 = self.tag("Drawback 2")
        with self.narration("Second is, when there are many students", 10):
            self.play(
                FadeOut(tag1), FadeIn(tag2),
                *[d.animate.set_opacity(1) for d in normals],
            )
            extra = extra_points(N_EXTRA)
            lbl = assign(extra, self.cents)
            self.extra_dots = Group(*[
                self.dot(p, CLUSTER_COLORS[l], res=(6, 6))
                for p, l in zip(extra, lbl)])
            self.play(LaggedStart(
                *[FadeIn(d, scale=0.3) for d in self.extra_dots],
                lag_ratio=0.02), run_time=3)

        # --- ...and more factors: 2D -> 3D ------------------------------
        with self.narration("and more factors come into play", 10):
            self.go_3d()

        with self.narration("it is computationally expensive", 10):
            self.begin_ambient_camera_rotation(rate=0.15)
            self.wait(3.5)
            self.stop_ambient_camera_rotation()

    def go_3d(self):
        all_dots = Group(*self.normal_dots, *self.anom_dots, *self.extra_dots)
        zs = third_feature(len(all_dots))

        axes3d = ThreeDAxes(
            x_range=[0, 10, 1], y_range=[0, 100, 10], z_range=[0, 10, 1],
            x_length=9, y_length=4.8, z_length=4, tips=False,
            axis_config={"include_ticks": False, "stroke_color": GREY_B},
            z_axis_config={"include_ticks": False, "stroke_color": GREY_B},
        )
        # same origin as the 2D axes, so nothing jumps
        axes3d.shift(self.axes.c2p(0, 0) - axes3d.c2p(0, 0, 0))

        def lift(z):
            return axes3d.c2p(0, 0, z) - axes3d.c2p(0, 0, 0)

        # The camera orbits the scene origin, so centre the 3D cube on it
        # (instead of moving the camera's frame_center, which also drags the
        # fixed-in-frame subtitle around).
        mid = lift(5)

        z_label = Text("Sleep hours", font_size=26, color=TEAL_C)
        z_label.move_to(axes3d.c2p(0, 0, 10.8) - mid)

        # labels must not be skewed by the camera
        self.add_fixed_orientation_mobjects(self.x_label, self.y_label, z_label)

        self.play(FadeOut(self.axes), FadeIn(axes3d), run_time=0.8)
        self.move_camera(
            phi=68 * DEGREES, theta=-55 * DEGREES,
            added_anims=[mob.animate.shift(-mid)
                         for mob in (axes3d, self.x_label, self.y_label)] + [
                d.animate.shift(lift(z) - mid) for d, z in zip(all_dots, zs)],
            run_time=3.5,
        )
        self.play(FadeIn(z_label))