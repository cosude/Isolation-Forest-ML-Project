"""Chapter 1 - The anomaly detection problem.

Render a quick preview:   manim -pql ch1_anomaly_problem.py Ch1AnomalyProblem
Render final 1080p60:     manim -qh  ch1_anomaly_problem.py Ch1AnomalyProblem
(run these from inside the manim/ folder)
"""
import numpy as np
from manim import *

from common.data import HIGH_SCORERS_LOW_HOURS, LOW_SCORERS_HIGH_HOURS, normal_points
from common.narrated import NarratedScene
from common.style import (
    ANOMALY_COLOR, DOT_RADIUS, HOURS_COLOR, NORMAL_COLOR,
    NORMAL_REGION_COLOR, SCORE_COLOR,
)


class Ch1AnomalyProblem(NarratedScene):
    def construct(self):
        self.title_card("Chapter 1", "The anomaly detection problem")
        self.scene1_table()
        self.scene2_plot()
        self.scene3_expected_trend()
        self.scene4_high_scorers()
        self.scene5_low_scorers()
        self.scene6_name_it()

    # ------------------------------------------------------------------
    # Scene 1: a table of hours / scores
    # ------------------------------------------------------------------
    def scene1_table(self):
        self.next_section("scene1_table")
        table = Table(
            [["5", "76"], ["7", "81"], ["...", "..."]],
            row_labels=[Text("Student 1"), Text("Student 2"), Text("...")],
            col_labels=[Text("Hours"), Text("Score")],
            include_outer_lines=True,
            line_config={"stroke_width": 1.5},
        ).scale(0.7)
        table.get_col_labels()[0].set_color(HOURS_COLOR)
        table.get_col_labels()[1].set_color(SCORE_COLOR)
        self.table = table

        with self.narration(
            "Imagine we have collected study hours and exam scores "
            "of a bunch of students", 10
        ):
            self.play(Create(table), run_time=2)
        

    # ------------------------------------------------------------------
    # Scene 2: plot every student as a dot
    # ------------------------------------------------------------------
    def scene2_plot(self):
        self.next_section("scene2_plot")
        self.remove(self.table)
        axes = Axes(
            x_range=[0, 10, 1], y_range=[0, 100, 10],
            x_length=9, y_length=4.8, tips=False,
            axis_config={"include_numbers": False, "include_ticks": False,
                         "stroke_color": GREY_B},
        ).shift(UP * 0.5 + RIGHT * 0.3)
        x_label = Text("Studying hours", font_size=26, color=HOURS_COLOR)
        x_label.next_to(axes.x_axis, DOWN, buff=0.25)
        y_label = Text("Score", font_size=26, color=SCORE_COLOR)
        y_label.next_to(axes.y_axis, LEFT, buff=0.3).shift(UP * 1.5)
        self.axes = axes

        def make_dot(p, color=NORMAL_COLOR):
            return Dot(axes.c2p(*p), radius=DOT_RADIUS, color=color)

        normals = normal_points()
        self.normal_dots = VGroup(*[make_dot(p) for p in normals])
        self.high_dots = VGroup(*[make_dot(p) for p in HIGH_SCORERS_LOW_HOURS])
        self.low_dots = VGroup(*[make_dot(p) for p in LOW_SCORERS_HIGH_HOURS])
        self.all_dots = VGroup(self.normal_dots, self.high_dots, self.low_dots)

        # shrink the table into a corner while the axes appear
        with self.narration(
            "Then we plot each student on a two-dimensional graph", 10
        ):
            self.play(
                Create(axes),
                run_time=2,
            )

        with self.narration(
            "where the x-axis shows study hours", 10
        ):
            self.play(FadeIn(x_label), run_time=0.5)
            p = normals[0]
            point = axes.c2p(*p)

            x_projection = DashedLine(
                axes.c2p(p[0], 0),
                point,
                color=GREY_B,
            )

            self.play(
                Create(x_projection), run_time=1.0
            )

        with self.narration(
            "and the y-axis shows score", 10
        ):
            self.play(FadeIn(y_label), run_time=0.5)

            # Draw horizontal line from y-axis
            y_projection = DashedLine(
                axes.c2p(0, p[1]),
                point,
                color=GREY_B,
            )

            self.play(
                Create(y_projection), run_time=1.0
            )

            # Show first student dot
            self.play(
                FadeIn(self.normal_dots[0], scale=3), run_time=0.5
            )

            # Remove projection lines
            self.play(
                FadeOut(x_projection),
                FadeOut(y_projection),
                run_time=0.4,
            )

        # All remaining students appear
        self.play(
            LaggedStart(
                *[FadeIn(d, scale=0.3) for d in self.normal_dots[1:]],
                *[FadeIn(d, scale=0.3) for d in self.high_dots],
                *[FadeIn(d, scale=0.3) for d in self.low_dots],
                lag_ratio=0.04,
            ),
            run_time=2.5,
        )

    # ------------------------------------------------------------------
    # Scene 3: the expected trend (green ellipse)
    # ------------------------------------------------------------------
    def scene3_expected_trend(self):
        self.next_section("scene3_trend")
        axes = self.axes
        p0, p1 = axes.c2p(0, 10), axes.c2p(7.5, 92.5)
        vec = p1 - p0
        ellipse = Ellipse(
            width=np.linalg.norm(vec) * 1.25, height=1.5,
            color=NORMAL_REGION_COLOR, stroke_width=5, fill_opacity=0.08,
        ).rotate(np.arctan2(vec[1], vec[0])).move_to((p0 + p1) / 2)
        self.ellipse = ellipse

        with self.narration(
            "We expect students who spend more time studying to score higher, "
            "and vice versa", 10
        ):
            self.play(Create(ellipse), run_time=2.5)

    # ------------------------------------------------------------------
    # Scene 4: high scorers who study very little
    # ------------------------------------------------------------------
    def scene4_high_scorers(self):
        self.next_section("scene4_high")
        circle = Circle(color=ANOMALY_COLOR, stroke_width=5).surround(
            self.high_dots, buffer_factor=1.6)
        self.circle_high = circle

        with self.narration(
            "However, there are interesting cases where high-scorers "
            "study very little", 10
        ):
            self.play(FadeOut(self.ellipse))
            self.play(Create(circle), run_time=1.5)

    # ------------------------------------------------------------------
    # Scene 5: low scorers who study a lot
    # ------------------------------------------------------------------
    def scene5_low_scorers(self):
        self.next_section("scene5_low")
        blob = SurroundingRectangle(
            self.low_dots, color=BLUE_C, buff=0.35, corner_radius=0.35,
            stroke_width=5)
        self.blob_low = blob

        with self.narration("and low-scorers study a lot!", 10):
            self.play(Create(blob), run_time=1.5)

    # ------------------------------------------------------------------
    # Scene 6: name the concept
    # ------------------------------------------------------------------
    def scene6_name_it(self):
        self.next_section("scene6_name")
        anomalies = VGroup(*self.high_dots, *self.low_dots)

        with self.narration("These students are called anomalies, or outliers", 10):
            self.play(
                FadeOut(self.circle_high), FadeOut(self.blob_low),
                *[d.animate.set_color(ANOMALY_COLOR).scale(1.4) for d in anomalies],
                run_time=1.5,
            )
            self.play(LaggedStart(
                *[Indicate(d, color=ANOMALY_COLOR, scale_factor=1.8)
                  for d in anomalies], lag_ratio=0.15))

        with self.narration(
            "And the task of finding them is called anomaly detection", 10
        ):
            title = Text("Anomaly detection", weight=BOLD, font_size=48)
            title.to_edge(UP, buff=0.6)
            self.play(Write(title))
            self.wait(1)

        self.clear_subtitle()
        self.play(FadeOut(*self.mobjects))