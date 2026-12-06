"""On-screen references (shown when the material is presented) + final list."""
from manim import DR, Text, UP

REF_ISOLATION_FOREST = (
    "F. T. Liu, K. M. Ting, Z.-H. Zhou. Isolation Forest. IEEE ICDM, 2008."
)
REF_PREISS = (
    "R. Preiss. Data Structures and Algorithms with Object-\n"
    "Oriented Design Patterns in Java. Wiley, 1999."
)
ALL_REFERENCES = [REF_ISOLATION_FOREST, REF_PREISS.replace("-\n", "-")]


def ref_mobject(text: str) -> Text:
    """Small grey citation, bottom-right, just above the subtitle."""
    t = Text(text, font_size=18, color="#9aa0a6", line_spacing=0.8)
    return t.to_corner(DR, buff=0.4).shift(UP * 0.75)