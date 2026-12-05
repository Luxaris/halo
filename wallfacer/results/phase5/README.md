# Phase 5 eval records

Each run directory holds the eval's `metrics.json` and, for the Panel T runs and the stage C leaderboard, the full
reports. The per-seed reports (`seed*.json`) and trajectories (`seed*.trajectories.jsonl`) of the dev-panel evals of
candidate adapters (34 files, 136 MB) are not in the tree: they live in the private Hugging Face dataset
`Von-Neumann/wallfacer-dev-runs` under `phase5/<run>/`, listed with their sha256 in `dev-runs.sha256`. To put them back:

    python wallfacer/results/phase5/fetch_dev_runs.py

Everything computed from them (the `g1.json` and `REPORT.md` files under `wallfacer/results/rft/`) is in the tree.
`smoke-dev-1767810fcf40-1202-0250` keeps its files (tests read them) and `hintab-dev-f93243142124-1203-1928` keeps its
trajectories (the site build reads them).
