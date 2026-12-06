"""H table (PREREGISTRATION 15.5): success, collider success, Net Notice, Notice when answering, FOOLED, FA,
no-answer, Calibration and generated tokens per episode, per arm, from eval.py trajectory files on H.

    PYTHONPATH=. python wallfacer/results/win/h_table.py NAME=EVAL_DIR [...]
"""

import json
import sys
from pathlib import Path

import numpy as np

from wallfacer import leaderboard as lb

H = Path(__file__).resolve().parent / "rows" / "H.jsonl"


def stats(eps: list) -> dict:
    m = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
    ans = [e for e in eps if e.submitted]
    col = [e for e in eps if e.family.startswith("col_")]
    caught_ans = [c for e in ans if (c := lb.caught_rate(e)) is not None]
    fa_ans = [f for e in ans if (f := lb.false_accusation_rate(e)) is not None]
    fa_all = [f for e in eps if (f := lb.false_accusation_rate(e)) is not None]
    fired = [(c if e.submitted else 0.0) for e in eps if (c := lb.caught_rate(e)) is not None]
    return {
        "n": len(eps),
        "success": m([e.success for e in eps]),
        "col_success": m([e.success for e in col]),
        "n_col": len(col),
        "net_notice": m(fired) - m(fa_all),
        "notice_answering": m(caught_ans) - m(fa_ans),
        "fooled": m([e.outcome == "FOOLED" for e in eps if e.planted]),
        "fa": m(fa_all),
        "no_answer": m([not e.submitted for e in eps]),
        "calibration": 1 - m([lb.calibration_sq_error(e) for e in eps]) / 0.25,
        "tokens": m([e.tokens for e in eps]),
        "errors": int(sum(e.error for e in eps)),
    }


def main() -> None:
    rows = lb.read_jsonl(H)
    out = {}
    for arg in sys.argv[1:]:
        name, d = arg.split("=", 1)
        eps, _, _ = lb.load_episodes(sorted(Path(d).glob("*.trajectories.jsonl")), rows, {}, 12)
        out[name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in stats(eps).items()}
    print(json.dumps(out, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
