"""On-screen references (shown when the material is presented) + final list."""
from manim import DR, Text, UP

REF_ISOLATION_FOREST = (
    "F. T. Liu, K. M. Ting, Z.-H. Zhou. Isolation Forest. IEEE ICDM, 2008."
)
REF_PREISS = (
    "B. R. Preiss. Data Structures and Algorithms with Object-\n"
    "Oriented Design Patterns in Java. Wiley, 1999."
)
ALL_REFERENCES = [REF_ISOLATION_FOREST, REF_PREISS.replace("-\n", "-")]

# Full list for the outro / video description (each entry = list of lines)
FULL_REFERENCES = [
    ["[1] F. T. Liu, K. M. Ting and Z.-H. Zhou. Isolation Forest.",
     "      In 2008 Eighth IEEE International Conference on Data Mining (ICDM),",
     "      pp. 413-422, 2008."],
    ["[2] B. R. Preiss. Data Structures and Algorithms with Object-Oriented",
     "      Design Patterns in Java. Wiley, 1999."],
    ["[3] The Manim Community Developers. Manim: Mathematical Animation",
     "      Framework. https://www.manim.community/"],
]


def ref_mobject(text: str) -> Text:
    """Small grey citation, bottom-right, just above the subtitle."""
    t = Text(text, font_size=18, color="#9aa0a6", line_spacing=0.8)
    return t.to_corner(DR, buff=0.4).shift(UP * 0.75)