"""Render chapters and join them into one video (works on Windows/macOS/Linux).

    python render.py                 # 480p preview of every chapter
    python render.py final           # 1080p60 of every chapter + full_video.mp4
    python render.py final 3 4       # only chapters 3 and 4 (no joining)
    python render.py 2               # preview of chapter 2 only

Run it from inside the manim/ folder.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (file, scene class) -- add new chapters at the end
CHAPTERS = [
    ("ch1_anomaly_problem.py", "Ch1AnomalyProblem"),
    ("ch2_common_methods.py", "Ch2CommonMethods"),
    ("ch3_isolating_anomalies.py", "Ch3IsolatingAnomalies"),
    ("ch4_anomaly_score.py", "Ch4AnomalyScore"),
    ("ch5_isolation_forest.py", "Ch5IsolationForest"),
]


def main():
    args = sys.argv[1:]
    final = "final" in args
    wanted = [int(a) for a in args if a.isdigit()]
    quality, folder = ("h", "1080p60") if final else ("l", "480p15")
    chosen = [c for n, c in enumerate(CHAPTERS, 1) if not wanted or n in wanted]

    outputs = []
    for file, scene in chosen:
        print(f"\n=== Rendering {scene} ({folder}) ===")
        subprocess.run(
            [sys.executable, "-m", "manim", f"-q{quality}", file, scene],
            cwd=HERE, check=True)
        outputs.append(HERE / "media" / "videos" / Path(file).stem / folder
                       / f"{scene}.mp4")

    if final and not wanted:
        list_file = HERE / "concat.txt"
        list_file.write_text(
            "".join(f"file '{p.as_posix()}'\n" for p in outputs),
            encoding="utf-8")
        print("\n=== Joining chapters -> full_video.mp4 ===")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
             "-i", str(list_file), "-c", "copy", str(HERE / "full_video.mp4")],
            check=True)
        print("Done: full_video.mp4")


if __name__ == "__main__":
    main()