"""Base scene: on-screen subtitles + automatic .srt export.

Usage inside a scene:

    with self.narration("Imagine you have collected studying hours."):
        self.play(Create(axes))
        self.play(FadeIn(dots))

The subtitle appears when the block starts and stays until the block ends.
If the animations are shorter than the estimated speaking time, the scene
waits for the rest, so visuals and narration stay in sync.
At the end of rendering, subtitles/<SceneName>.srt is written (useful for
YouTube/TikTok captions and for post-production).
"""
from contextlib import contextmanager
from pathlib import Path

from manim import (
    BackgroundRectangle, DOWN, FadeIn, FadeOut, Scene, Text, VGroup, UP,
    config,
)

from .style import BG_COLOR, SUBTITLE_FONT_SIZE


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class NarratedScene(Scene):
    WORDS_PER_SECOND = 2.6   # speaking speed used to estimate a line's duration
    MIN_LINE_SECONDS = 1.5

    def setup(self):
        self.camera.background_color = BG_COLOR
        self._cues = []          # (start, end, text)
        self._subtitle = None

    # ---------- subtitles ----------
    def _make_subtitle(self, text: str) -> VGroup:
        t = Text(text, font_size=SUBTITLE_FONT_SIZE)
        max_w = config.frame_width - 1.5
        if t.width > max_w:
            t.scale_to_fit_width(max_w)
        bg = BackgroundRectangle(t, color=BG_COLOR, fill_opacity=0.65, buff=0.12)
        sub = VGroup(bg, t)
        sub.to_edge(DOWN, buff=0.35)
        return sub

    @contextmanager
    def narration(self, text: str, seconds: float | None = None):
        if seconds is None:
            seconds = max(self.MIN_LINE_SECONDS,
                          len(text.split()) / self.WORDS_PER_SECOND)
        if self._subtitle is not None:
            self.remove(self._subtitle)
        self._subtitle = self._make_subtitle(text)
        self.add(self._subtitle)
        start = self.renderer.time
        yield
        remaining = seconds - (self.renderer.time - start)
        if remaining > 0.01:
            self.wait(remaining)
        self._cues.append((start, self.renderer.time, text))

    def clear_subtitle(self):
        if self._subtitle is not None:
            self.remove(self._subtitle)
            self._subtitle = None

    # ---------- title card ----------
    def title_card(self, small: str, big: str, hold: float = 1.5):
        a = Text(small, font_size=28, color="#9aa0a6")
        b = Text(big, font_size=52, weight="BOLD")
        card = VGroup(a, b).arrange(DOWN, buff=0.3)
        self.play(FadeIn(card, shift=UP * 0.3))
        self.wait(hold)
        self.play(FadeOut(card))

    # ---------- export ----------
    def tear_down(self):
        super().tear_down()
        if not self._cues:
            return
        out_dir = Path("subtitles")
        out_dir.mkdir(exist_ok=True)
        lines = []
        for i, (a, b, text) in enumerate(self._cues, 1):
            lines += [str(i), f"{_srt_time(a)} --> {_srt_time(b)}", text, ""]
        (out_dir / f"{type(self).__name__}.srt").write_text(
            "\n".join(lines), encoding="utf-8")