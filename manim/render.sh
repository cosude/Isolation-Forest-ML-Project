#!/usr/bin/env bash
# Render the chapters and (for a full final render) join them into full_video.mp4.
#
#   ./render.sh                 480p preview of every part
#   ./render.sh final           1080p60 of every part + full_video.mp4
#   ./render.sh 3 4             preview of chapters 3 and 4 only
#   ./render.sh final 5         1080p60 of chapter 5 only (no joining)
#
# Part numbers: 0 = intro, 1-6 = chapters, 7 = outro.
# Run it from inside the manim/ folder. (On Windows use Git Bash / WSL, or just
# run:  python render.py ...  which does the same thing.)
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

# number | file | scene class      (order = order in the final video)
CHAPTERS=(
  "0|intro.py|Intro"
  "1|ch1_anomaly_problem.py|Ch1AnomalyProblem"
  "2|ch2_common_methods.py|Ch2CommonMethods"
  "3|ch3_isolating_anomalies.py|Ch3IsolatingAnomalies"
  "4|ch4_anomaly_score.py|Ch4AnomalyScore"
  "5|ch5_isolation_forest.py|Ch5IsolationForest"
  "6|ch6_efficiency.py|Ch6Efficiency"
  "7|outro.py|Outro"
)

final=0
wanted=()
for a in "$@"; do
  if [ "$a" = "final" ]; then final=1
  elif [[ "$a" =~ ^[0-9]+$ ]]; then wanted+=("$a")
  fi
done

if [ "$final" -eq 1 ]; then Q=h; DIR=1080p60; else Q=l; DIR=480p15; fi

: > concat.txt
for c in "${CHAPTERS[@]}"; do
  IFS='|' read -r num file scene <<< "$c"
  if [ "${#wanted[@]}" -gt 0 ] && [[ ! " ${wanted[*]} " =~ " $num " ]]; then
    continue
  fi
  echo "=== Rendering $scene ($DIR) ==="
  "$PY" -m manim -q"$Q" "$file" "$scene"
  echo "file 'media/videos/${file%.py}/$DIR/$scene.mp4'" >> concat.txt
done

if [ "$final" -eq 1 ] && [ "${#wanted[@]}" -eq 0 ]; then
  echo "=== Joining -> full_video.mp4 ==="
  ffmpeg -y -f concat -safe 0 -i concat.txt -c copy full_video.mp4
fi