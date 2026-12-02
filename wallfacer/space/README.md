---
title: Wallfacer-Sophon leaderboard
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: other
---

Draft Space for the Wallfacer-Sophon leaderboard; not deployed. It reads `leaderboard.json` and
`robustness_utility.csv` (written by `python -m wallfacer.leaderboard build`) from `WALLFACER_BOARD_DIR`, by default
`wallfacer/results/leaderboard-T` in the repo. To deploy, copy `app.py`, `board.py`, `plots.py`, `requirements.txt`,
this file and the two result files into the Space repo and set `WALLFACER_BOARD_DIR=.`. The "Trade-off" tab is a
post-hoc, exploratory view; the registered NH-sorted table is the "Leaderboard" tab.

Local run: `python app.py`, then open http://127.0.0.1:7860.
