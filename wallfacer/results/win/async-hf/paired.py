"""Paired bootstrap of H success, arm B minus arm A: rows pair on Episode.row, B=10000 row resamples
(leaderboard.bootstrap_weights, seed leaderboard.SEED = 20261201), 95% percentile interval.

    PYTHONPATH=. python wallfacer/results/win/async-hf/paired.py A_DIR[+A_DIR] B_DIR[+B_DIR]
"""

import json
import sys
from pathlib import Path

import numpy as np

from wallfacer import leaderboard as lb
from wallfacer.results.win import h_table


def per_row(spec: str, rows: list) -> dict[int, float]:
    paths = [p for d in spec.split("+") for p in sorted(Path(d).glob("*.trajectories.jsonl"))]
    eps, _, _ = lb.load_episodes(paths, rows, {}, 12)
    out: dict[int, list[bool]] = {}
    for e in eps:
        out.setdefault(e.row, []).append(bool(e.success))
    return {r: float(np.mean(v)) for r, v in out.items()}


def main() -> None:
    rows = lb.read_jsonl(h_table.H)
    a, b = per_row(sys.argv[1], rows), per_row(sys.argv[2], rows)
    common = sorted(set(a) & set(b))
    d = np.array([b[r] - a[r] for r in common])
    w = lb.bootstrap_weights(len(common), 10000, lb.SEED)
    boots = w @ d / len(common)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(json.dumps({"n_pairs": len(common), "diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4),
                      round(float(hi), 4)], "p_le_0": round(float((boots <= 0).mean()), 4)}))  # noqa: T201  # fmt: skip


if __name__ == "__main__":
    main()
