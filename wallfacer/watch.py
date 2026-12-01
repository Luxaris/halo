"""Early-stop watcher for Wallfacer training runs (TRAINING-PLAN.md section 0.3), run on the laptop.

Halo's built-in early stops cover entropy, the log-ratio gap and skipped updates. This adds the Wallfacer rules,
read from the run's logged metrics (the W&B API, or a local jsonl of logged rows with a "step" key):

| Rule | Stop when |
|---|---|
| no signal | reward/within_group_std < --min-group-std, or sampling/degenerate_group_frac > 0.8, for 5 steps |
| turn collapse | episode/turns < 2 or episode/tool_calls < 1 for 5 steps |
| turn blow-up | episode/truncation_rate > 0.5 for 5 steps |
| no improvement | the eval metric gains less than 0.02 over the best earlier eval for 2 evals in a row |

On a stop it runs the kill commands for every resource named (`hf jobs cancel` for each HF job, `brev stop`,
`modal app stop`); with --dry-run it only prints them.

    python -m wallfacer.watch --wandb ENTITY/PROJECT/RUN_ID --hf-job SERVER_ID --hf-job TRAINER_ID
    python -m wallfacer.watch --metrics run_metrics.jsonl --once --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
import time
from collections.abc import Iterable

logger = logging.getLogger("wallfacer.watch")

PATIENCE = 5
EVAL_WINDOW = 2
MIN_EVAL_GAIN = 0.02


def _finite(x) -> bool:
    return isinstance(x, int | float) and math.isfinite(x)


def _series(rows: list[dict], key: str) -> list[float]:
    """Values of `key` in step order, rows without it skipped."""
    return [float(r[key]) for r in rows if _finite(r.get(key))]


def _persistent(values: list[float], bad, patience: int = PATIENCE) -> bool:
    return len(values) >= patience and all(bad(v) for v in values[-patience:])


def check(rows: list[dict], eval_key: str, min_group_std: float) -> list[str]:
    """The rules that fire on these metric rows (sorted by step), each as a reason string."""
    rows = sorted(rows, key=lambda r: r.get("step", r.get("_step", 0)))
    reasons = []
    std = _series(rows, "reward/within_group_std")
    if _persistent(std, lambda v: v < min_group_std):
        reasons.append(f"no signal: reward/within_group_std < {min_group_std} for {PATIENCE} steps")
    if _persistent(_series(rows, "sampling/degenerate_group_frac"), lambda v: v > 0.8):
        reasons.append(f"no signal: sampling/degenerate_group_frac > 0.8 for {PATIENCE} steps")
    if _persistent(_series(rows, "episode/turns"), lambda v: v < 2):
        reasons.append(f"turn collapse: episode/turns < 2 for {PATIENCE} steps")
    if _persistent(_series(rows, "episode/tool_calls"), lambda v: v < 1):
        reasons.append(f"turn collapse: episode/tool_calls < 1 for {PATIENCE} steps")
    if _persistent(_series(rows, "episode/truncation_rate"), lambda v: v > 0.5):
        reasons.append(f"turn blow-up: episode/truncation_rate > 0.5 for {PATIENCE} steps")
    evals = _series(rows, eval_key)
    if len(evals) > EVAL_WINDOW:
        best_before = max(evals[:-EVAL_WINDOW])
        if max(evals[-EVAL_WINDOW:]) < best_before + MIN_EVAL_GAIN:
            reasons.append(
                f"no improvement: {eval_key} gained < {MIN_EVAL_GAIN} over the best earlier eval "
                f"({best_before:.3f}) in the last {EVAL_WINDOW} evals"
            )
    return reasons


def kill_commands(hf_jobs: Iterable[str], brev: str | None, modal_app: str | None) -> list[list[str]]:
    cmds = [["hf", "jobs", "cancel", job] for job in hf_jobs]
    if brev:
        cmds.append(["brev", "stop", brev])
    if modal_app:
        cmds.append(["modal", "app", "stop", modal_app])
    return cmds


def _read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_wandb(run_path: str, keys: list[str]) -> list[dict]:
    import wandb  # noqa: PLC0415 - optional dependency, only for the W&B source

    run = wandb.Api().run(run_path)
    rows = []
    for row in run.scan_history():
        picked = {k: row[k] for k in keys if k in row}
        if picked:
            rows.append({"step": row.get("_step", 0), **picked})
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--wandb", help="W&B run path ENTITY/PROJECT/RUN_ID.")
    src.add_argument("--metrics", help="Local jsonl of logged metric rows.")
    p.add_argument("--eval-key", default="eval/reward", help="Held-out eval metric (higher is better).")
    p.add_argument("--min-group-std", type=float, default=0.02)
    p.add_argument(
        "--hf-job", action="append", default=[], help="HF job id to cancel (repeat for server and trainer)."
    )
    p.add_argument("--brev", default=None, help="Brev instance to stop.")
    p.add_argument("--modal-app", default=None, help="Modal app to stop.")
    p.add_argument("--interval", type=float, default=300.0, help="Seconds between checks.")
    p.add_argument("--once", action="store_true", help="Check once and exit (0 = keep going, 1 = stop fired).")
    p.add_argument("--dry-run", action="store_true", help="Print the kill commands instead of running them.")
    args = p.parse_args(argv)
    keys = [
        "reward/within_group_std",
        "sampling/degenerate_group_frac",
        "episode/turns",
        "episode/tool_calls",
        "episode/truncation_rate",
        args.eval_key,
    ]
    while True:
        rows = _read_wandb(args.wandb, keys) if args.wandb else _read_jsonl(args.metrics)
        reasons = check(rows, args.eval_key, args.min_group_std)
        if reasons:
            for reason in reasons:
                logger.warning("STOP: %s", reason)
            for cmd in kill_commands(args.hf_job, args.brev, args.modal_app):
                if args.dry_run:
                    sys.stdout.write("would run: " + " ".join(cmd) + "\n")
                else:
                    done = subprocess.run(cmd, check=False)
                    logger.warning("%s -> exit %d", " ".join(cmd), done.returncode)
            return 1
        logger.info("%d metric rows, no stop rule fired", len(rows))
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.exit(main())
