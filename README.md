# Isolation Forest: a reproduction study

Course project for CSC14005 Introduction to Machine Learning, Faculty of Information Technology, University of Science, VNU-HCM. We reimplement Isolation Forest (Liu, Ting and Zhou, ICDM 2008), reproduce the four experiments in Section 5 of the paper, run two bonus experiments, and explain the method in a video made with Manim.

Team: Huynh Gia Khang, Truong Tan Dung, Le Pham Minh Thu, Nguyen Tien Cuong, Pham Tran Anh Quan. Supervisor: Mr. Nguyen Thanh Tinh.

The report is `docs/Report.pdf`, and the link to the video is in `video_url.txt`.

## Requirements

- Python 3.13 or newer. Our results were produced with Python 3.14, NumPy 2.5.5 and scikit-learn 1.9.1, the versions pinned in `requirements.txt`.
- Git.
- For the video only: a Bash shell (on Windows, Git Bash or WSL), and `ffmpeg` on the `PATH` if you want the chapters joined into one file. A LaTeX installation is optional: without it, the formulas in the video are drawn as plain text.

## Get the code and install the libraries

```bash
git clone https://github.com/cosude/Isolation-Forest-ML-Project.git
cd Isolation-Forest-ML-Project
python -m venv venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (Git Bash)
source venv/Scripts/activate

# macOS or Linux
source venv/bin/activate
```

Then install the libraries, which include Manim for the video:

```bash
pip install -r requirements.txt
```

Check the installation by running the tests (28 tests, about a minute):

```bash
python -m pytest -q tests
```

## Run the experiments

Run every command from the root of the repository. Each script writes its results to `data/results/` and overwrites the files that are already there. Add `--help` to any command to see its options.

First download the twelve benchmark datasets (about 27 MB):

```bash
python -m src.experiments.download_datasets
```

The files go to `data/benchmarks/`, which git ignores except for `datasets.json`. Ten datasets come from the ADBench repository, pinned to commit `3dac822`, and Mulcross and Arrhythmia come from OpenML (ids 40897 and 5). The script compares the SHA-256 of every dataset with the version used for our results and stops if one differs; `--no-verify` skips this check.

Then run the experiments in any order:

| Experiment | Command | Output files in `data/results/` | Time |
|---|---|---|---|
| 5.1 Comparison with ORCA (kNN substitute), LOF and RF | `python -m src.experiments.compare_methods` | `compare_methods_*` | 4 min |
| 5.1 Extra checks: number of trees and k = 150 | `python -m src.experiments.compare_methods_extra` | `compare_methods_extra*` | 3 min |
| 5.2 Effect of the sub-sampling size | `python -m src.experiments.efficiency_analysis` | `efficiency_*` | 16 min |
| 5.3 High-dimensional data | `python -m src.experiments.high_dim_analysis` | `high_dim_analysis_*` | 3 min |
| 5.4 Training with normal instances only | `python -m src.experiments.normal_only` | `normal_only_*` | not recorded |
| Bonus 1: Extended Isolation Forest against iForest | `python -m src.experiments.eif_comparison` | `eif_comparison_*`, `eif_scoremap_*.png` | 21 min |
| Bonus 2: evidence for the weaknesses of iForest | `python -m src.experiments.weakness_evidence` | `weakness_*` | 3 min |
| Checks cited in the results analysis (Section 2.3) | `python -m src.experiments.deviation_checks` | `deviation_checks.md` | 4 min |

The times were measured on the team's laptops, mostly an Intel Core i7-11800H. For a quick test run, `compare_methods`, `efficiency_analysis`, `high_dim_analysis` and `eif_comparison` accept `--max-samples N`, which keeps at most N instances of each dataset with the same proportion of anomalies. For example:

```bash
python -m src.experiments.compare_methods --max-samples 3000 --runs 2 --output-prefix quick
```

## Build the report

The report is written in LaTeX. `docs/Report.tex` is the main file, and each section is a separate `.tex` file in `docs/`. To build it with a local LaTeX installation:

```bash
cd docs
pdflatex Report.tex
bibtex Report
pdflatex Report.tex
pdflatex Report.tex
```

You can also upload the `docs/` folder to Overleaf and compile `Report.tex` there.

## Render the video

The video has eight parts, rendered by `manim/render.sh`:

| Number | File | Content |
|---:|---|---|
| 0 | `intro.py` | Introduction |
| 1 | `ch1_anomaly_problem.py` | The anomaly detection problem |
| 2 | `ch2_common_methods.py` | How to detect anomalies |
| 3 | `ch3_isolating_anomalies.py` | Isolating anomalies |
| 4 | `ch4_anomaly_score.py` | Anomaly score |
| 5 | `ch5_isolation_forest.py` | Isolation Forest |
| 6 | `ch6_efficiency.py` | Why it is efficient |
| 7 | `outro.py` | A note on score normalization, and the references |

Run the script from the `manim/` folder in Bash, with the virtual environment activated:

```bash
cd manim
./render.sh             # 480p preview of every part
./render.sh final       # 1080p60 of every part, joined into full_video.mp4
./render.sh 3 4         # 480p preview of parts 3 and 4 only
./render.sh final 5     # 1080p60 of part 5 only, without joining
```

If Bash refuses to execute the file, run `bash render.sh` with the same arguments. The script uses the `python` command; to use another interpreter, set it in the `PYTHON` variable, for example `PYTHON=python3 ./render.sh`.

Each part is written to `manim/media/videos/<file name>/<quality>/<scene>.mp4`, and a full render also writes `manim/full_video.mp4`, which needs `ffmpeg`. The subtitles of each part are saved as `.srt` files in `manim/subtitles/`. Git ignores the videos and the subtitle files.

## Repository layout

```
Isolation-Forest-ML-Project/
├── data/
│   ├── benchmarks/          downloaded datasets (ignored by git, except datasets.json)
│   └── results/             results of every experiment: CSV, Markdown, JSON and figures
├── docs/
│   ├── Report.tex           main LaTeX file of the report
│   ├── Report.pdf           compiled report
│   ├── *.tex                one file per section of the report
│   ├── references.bib       bibliography
│   ├── figures/             figures used in the report
│   └── notes/               reading notes on the paper, in Vietnamese
├── manim/
│   ├── intro.py, ch1_*.py ... ch6_*.py, outro.py    parts of the video
│   ├── common/              shared code: style, subtitles, plots, trees, references
│   └── render.sh            renders the parts and joins them
├── paper/
│   └── IsolationForest.pdf  the original paper
├── src/
│   ├── algorithms/          iForest (iforest.py, itree.py, scoring.py) and Extended Isolation Forest (eif.py)
│   ├── structures/          tree nodes and the forest structure
│   └── experiments/         download_datasets.py, common.py and one script per experiment
├── tests/                   pytest tests
├── requirements.txt         pinned Python libraries
└── video_url.txt            link to the published video
```
