#!/usr/bin/env bash
# Usage: ./render.sh        -> 480p preview of every chapter
#        ./render.sh final  -> 1080p60 + concatenated video
set -e
cd "$(dirname "$0")"

# Add new chapters here as "file.py:SceneClass"
CHAPTERS=(
  "ch1_anomaly_problem.py:Ch1AnomalyProblem"
  "ch2_common_methods.py:Ch2CommonMethods"
  "ch3_isolating_anomalies.py:Ch3IsolatingAnomalies"
  "ch4_anomaly_score.py:Ch4AnomalyScore"
  "ch5_isolation_forest.py:Ch5IsolationForest"
)

if [ "$1" = "final" ]; then Q=h; DIR=1080p60; else Q=l; DIR=480p15; fi

: > concat.txt
for c in "${CHAPTERS[@]}"; do
  file="${c%%:*}"; scene="${c##*:}"
  manim -q$Q "$file" "$scene"
  echo "file 'media/videos/${file%.py}/$DIR/$scene.mp4'" >> concat.txt
done

if [ "$1" = "final" ]; then
  ffmpeg -y -f concat -safe 0 -i concat.txt -c copy full_video.mp4
fi