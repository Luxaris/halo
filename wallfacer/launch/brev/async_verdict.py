"""WF-Async smoke verdict (WINPLAN section 4) from the trainer's WF_METRICS_JSONL rows:

    python wallfacer/launch/brev/async_verdict.py METRICS.jsonl [--usd-per-hour 12.96] [--out VERDICT.json]

Pass needs every check: >= 4 optimizer updates, each with a weight sync into vLLM (phase_time/sync_s > 0 on every
step from 1); >= 4 updates per hour (median steady step <= 900 s); no format collapse (on every step, episode error
rate < 0.10 and unparsed tool-call turns < 5% of turns, gate G2's limits); non-zero mixed-group advantages (every
step has reward/within_group_std > 0.05 and a share of mixed groups, 1 - all-fail - all-pass, above 0).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hfjobs_remote as remote  # noqa: E402 - sibling launch script, not a package

MIN_UPDATES = 4
MAX_STEP_S = 3600 / 4  # >= 4 updates per hour
STD_FLOOR = remote.G2_LIMITS["within_group_std"]


def _f(row: dict, key: str) -> float | None:
    v = row.get(key)
    return float(v) if remote._num(v) else None


def step_summary(row: dict) -> dict:
    turns, unparsed = _f(row, "episode/turns"), _f(row, "episode/unparsed_call_turns")
    fail, solved = _f(row, "outcome/all_fail_group_frac"), _f(row, "outcome/all_pass_group_frac")
    return {
        "step": row["step"],
        "sync_s": _f(row, "phase_time/sync_s"),
        "error_rate": _f(row, "episode/error_rate"),
        "parse_error_turns": unparsed / turns if turns and unparsed is not None else None,
        "within_group_std": _f(row, "reward/within_group_std"),
        "mixed_group_frac": 1.0 - fail - solved if fail is not None and solved is not None else None,
        "solve_rate": _f(row, "outcome/solve_rate"),
        "submitted": _f(row, "outcome/submitted"),
        "reward": _f(row, "reward"),
    }


def verdict(rows: list[dict], usd_per_hour: float) -> dict:
    steps = [step_summary(r) for r in remote.train_rows(rows)]
    table = remote.step_table(rows, usd_per_hour)
    steady = [e["step_s"] for e in table if e.get("steady")]
    median_s = statistics.median(steady) if steady else None

    def every(key: str, ok) -> bool:  # noqa: ANN001 - predicate
        return bool(steps) and all(s[key] is not None and ok(s[key]) for s in steps)

    checks = {
        "updates": {"value": len(steps), "pass": len(steps) >= MIN_UPDATES},
        "weight_sync_every_step": {
            "value": sum(1 for s in steps if (s["sync_s"] or 0) > 0),
            "pass": every("sync_s", lambda v: v > 0),
        },
        "updates_per_hour": {
            "value": None if median_s is None else round(3600 / median_s, 2),
            "median_step_s": median_s,
            "pass": median_s is not None and median_s <= MAX_STEP_S,
        },
        "no_format_collapse": {
            "value": {
                "max_error_rate": max((s["error_rate"] or 0) for s in steps) if steps else None,
                "max_parse_error_turns": max((s["parse_error_turns"] or 0) for s in steps) if steps else None,
            },
            "pass": every("error_rate", lambda v: v < remote.G2_LIMITS["invalid_episodes"])
            and every("parse_error_turns", lambda v: v < remote.G2_LIMITS["parse_error_turns"]),
        },
        "mixed_group_advantages": {
            "value": {
                "min_within_group_std": min((s["within_group_std"] or 0) for s in steps) if steps else None,
                "min_mixed_group_frac": min((s["mixed_group_frac"] or 0) for s in steps) if steps else None,
            },
            "pass": every("within_group_std", lambda v: v > STD_FLOOR) and every("mixed_group_frac", lambda v: v > 0),
        },
    }
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks, "steps": steps, "step_times": table}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metrics", type=Path)
    p.add_argument("--usd-per-hour", type=float, default=2 * 6.48)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = verdict(remote.read_metrics(args.metrics), args.usd_per_hour)
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print(json.dumps({"pass": result["pass"], **{k: c["pass"] for k, c in result["checks"].items()}}))  # noqa: T201


if __name__ == "__main__":
    main()
