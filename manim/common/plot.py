"""Axes + labels shared by chapters (same position as in chapter 1)."""
from manim import Axes, DOWN, GREY_B, LEFT, RIGHT, Text, UP

from .style import HOURS_COLOR, SCORE_COLOR


def make_axes():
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
    return axes, x_label, y_label