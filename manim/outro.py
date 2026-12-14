"""Outro - note on score normalisation + references.

Preview:  manim -pql outro.py Outro
Final:    manim -qh  outro.py Outro
"""
from manim import *

from common.math_text import tex_or_text
from common.narrated import NarratedScene
from common.references import FULL_REFERENCES
from common.style import ANOMALY_COLOR


class Outro(NarratedScene):
    def construct(self):
        self.note_on_normalization()
        self.references()
        self.clear_subtitle()
        self.play(FadeOut(*self.mobjects))

    # ------------------------------------------------------------------
    def note_on_normalization(self):
        self.next_section("normalization_note")
        grey = dict(font_size=22, color=GREY_B)

        # --- the original paper ---------------------------------------------
        paper_lab = Text("Original paper", font_size=26, color=GREY_B)
        paper = tex_or_text(
            r"s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}",
            "s(x, n) = 2^( −E(h(x)) / c(n) )").scale(1.0)
        paper_leg = Text("n: number of samples", **grey)
        paper_h = tex_or_text(
            r"h(x) = e + c(\text{Size})", "h(x) = e + c(Size)",
            color=GREY_B).scale(0.85)

        # --- this video -------------------------------------------------------
        ours_lab = Text("This video", font_size=26, color=GREY_B)
        ours = tex_or_text(
            r"E\left(h(x) + c(\text{Size})\right)", "E( h(x) + c(Size) )",
            color=YELLOW).scale(1.15)
        ours_leg1 = Text("h(x) = e: edges from the root to a leaf (path length)",
                         **grey)
        ours_leg2 = Text("Size: size of the leaf node containing x", **grey)

        top = VGroup(paper_lab, paper, paper_leg, paper_h).arrange(DOWN, buff=0.22)
        bottom = VGroup(ours_lab, ours, ours_leg1, ours_leg2).arrange(
            DOWN, buff=0.22)
        VGroup(top, bottom).arrange(DOWN, buff=0.6).move_to([0, 0.35, 0])

        with self.narration(
            "One last note. In the original paper, the anomy score "
            "is also normalized between 0 and 1"
        ):
            self.play(FadeIn(paper_lab), Write(paper), run_time=2)
            self.play(FadeIn(paper_leg))

        with self.narration(
            "There, h(x) already includes the estimate c(Size) "
            "for the unbuilt subtree."
        ):
            self.play(Write(paper_h), run_time=1.5)

        with self.narration(
            "We left the normalization out and kept the raw average, "
            "because it is more intuitive"
        ):
            self.play(FadeIn(ours_lab), Write(ours), run_time=2)
            self.play(FadeIn(ours_leg1), FadeIn(ours_leg2))
            self.wait(1)

    # ------------------------------------------------------------------
    def references(self):
        self.next_section("references")
        title = Text("References", weight=BOLD, font_size=40)
        title.to_edge(UP, buff=0.6)
        entries = [
            VGroup(*[Text(line, font_size=22) for line in lines])
            .arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            for lines in FULL_REFERENCES]
        refs = VGroup(*entries).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        if refs.width > 12.5:
            refs.scale_to_fit_width(12.5)
        refs.next_to(title, DOWN, buff=0.6)

        old = [m for m in self.mobjects if m is not self._subtitle]
        with self.narration("Thanks for watching!", seconds=8):
            self.play(FadeOut(*old), FadeIn(title), run_time=1)
            self.play(LaggedStart(*[FadeIn(e, shift=UP * 0.2) for e in entries],
                                  lag_ratio=0.4), run_time=2.5)
            self.wait(2)