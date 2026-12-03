"""Shared look & feel. Every chapter imports from here so the video stays consistent."""
from manim import BLUE_C, GOLD, GREY_B, GREEN_C, RED_C

BG_COLOR = "#14161a"      # near-black, easier on the eyes than pure black

HOURS_COLOR = BLUE_C      # x axis label
SCORE_COLOR = GOLD        # y axis label (red is reserved for anomalies!)
NORMAL_COLOR = GREY_B     # normal points
ANOMALY_COLOR = RED_C     # anomalies, in EVERY chapter
NORMAL_REGION_COLOR = GREEN_C

DOT_RADIUS = 0.09
SUBTITLE_FONT_SIZE = 30

CLUSTER_COLORS = [GREEN_C, "#2fa4e7"]