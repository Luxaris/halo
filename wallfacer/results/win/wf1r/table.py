"""WF-1R screen table: h_table.stats (success, collider success, Net Notice, Notice when answering, FOOLED, FA,
no-answer, Calibration, tokens/ep) plus the tool-error share (kimi_sft.tool_error_share's rule: tool results
starting "Error", pooled over every tool result of the arm), on dev or H.

    PYTHONPATH=. python wallfacer/results/win/wf1r/table.py dev|H NAME=EVAL_DIR[:GLOB][+EVAL_DIR[:GLOB]...] [...]

GLOB picks the trajectory files of the dir (default *.trajectories.jsonl; e.g. seed0.trajectories.jsonl); "+" pools
several dirs into one arm (an H run split over two eval dirs).
"""

import json
import os
import sys
from pathlib import Path

from wallfacer import leaderboard as lb
from wallfacer.results.win import h_table

DEV = Path(os.environ.get("WALLFACER_DATA", "~/.cache/wallfacer/data")).expanduser() / "dev.jsonl"


def tool_errors(paths: list[Path]) -> float:
    errors = results = 0
    for path in paths:
        for record in lb.read_jsonl(path):
            for m in record.get("messages") or []:
                if m.get("role") == "tool":
                    results += 1
                    errors += str(m.get("content") or "").lstrip().startswith("Error")
    return errors / results if results else 0.0


def main() -> None:
    split, *arms = sys.argv[1:]
    rows = lb.read_jsonl(h_table.H if split == "H" else DEV)
    out = {}
    for arg in arms:
        name, specs = arg.split("=", 1)
        paths = []
        for spec in specs.split("+"):
            d, _, pattern = spec.partition(":")
            paths += sorted(Path(d).glob(pattern or "*.trajectories.jsonl"))
        eps, _, _ = lb.load_episodes(paths, rows, {}, 12)
        blob = h_table.stats(eps) | {"tool_error_share": tool_errors(paths)}
        out[name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in blob.items()}
    print(json.dumps(out, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
