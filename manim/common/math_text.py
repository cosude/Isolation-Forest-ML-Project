"""LaTeX with a safety net: if LaTeX is not installed, fall back to plain Text."""
from manim import MathTex, Text


def tex_or_text(tex: str, fallback: str, **kwargs):
    try:
        return MathTex(tex, **kwargs)
    except Exception:           # LaTeX missing / compile error
        return Text(fallback, font_size=kwargs.get("font_size", 40),
                    color=kwargs.get("color", "#ffffff"))