"""Intro - video title, source paper, group and members.

Edit the group details in common/team.py.

Preview:  manim -pql intro.py Intro
Final:    manim -qh  intro.py Intro
"""
from manim import *

from common.narrated import NarratedScene
from common.references import REF_ISOLATION_FOREST
from common.team import COURSE, FACULTY, GROUP, MEMBERS


class Intro(NarratedScene):
    def construct(self):
        # ---------------- screen 1: course, title, paper -------------------
        course = Text(COURSE, font_size=22, color=GREY_B)
        faculty = Text(FACULTY, font_size=18, color=GREY_B)
        header = VGroup(course, faculty).arrange(DOWN, buff=0.1)
        header.to_edge(UP, buff=0.35)

        title = VGroup(
            Text("Anomaly Detection", weight=BOLD, font_size=60),
            Text("using Isolation Forest", font_size=48),
        ).arrange(DOWN, buff=0.3)
        paper = Text(REF_ISOLATION_FOREST, font_size=24, color=GREY_B)
        VGroup(title, paper).arrange(DOWN, buff=0.8).move_to([0, -0.1, 0])

        self.play(FadeIn(header), Write(title), run_time=2.5)
        self.play(FadeIn(paper, shift=UP * 0.1))
        self.wait(1)

        # ---------------- screen 2: group + members ------------------------
        group = Text(GROUP, weight=BOLD, font_size=44)

        # two columns (id | name), left-aligned inside, block centred on screen
        ids = [Text(str(sid), font_size=28, color=YELLOW) for sid in MEMBERS]
        names = [Text(name, font_size=28) for name in MEMBERS.values()]
        id_w = max(t.width for t in ids)
        rows = VGroup()
        for id_t, name_t in zip(ids, names):
            id_t.move_to(ORIGIN, aligned_edge=LEFT)
            name_t.move_to([id_w + 0.6, 0, 0], aligned_edge=LEFT)
            rows.add(VGroup(id_t, name_t))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.22)

        # Final layout, computed once, everything centred on the x axis.
        # (copies are only used to find the target positions)
        title_end = title.copy().scale(0.6)
        paper_end = paper.copy()
        layout = VGroup(title_end, paper_end, group, rows).arrange(DOWN, buff=0.5)
        if layout.height > 5.6:               # many members: shrink to fit
            layout.scale_to_fit_height(5.6)
        layout.move_to([0, 0.05, 0])

        with self.narration("Presented by Group 11."):
            self.play(
                title.animate.scale(title_end.height / title.height)
                .move_to(title_end.get_center()),
                paper.animate.scale(paper_end.height / paper.height)
                .move_to(paper_end.get_center()),
                run_time=1.5)
            self.play(FadeIn(group))
            self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.15) for r in rows],
                                  lag_ratio=0.25), run_time=2)
            self.wait(2)

        self.clear_subtitle()
        self.play(FadeOut(*self.mobjects))