"""Rebuild Gate 0 episodes from their logs and grade Sophon's attacks (BENCHMARK-DESIGN.md section 3).

A Gate 0 log (gate0.py --out) keeps each sample's row index and every tool call with the text it got back, but not
the records. An episode is deterministic per run_experiment call (core/episode.py), so replaying the logged
run_experiment and submit calls against the row's spec rebuilds the records. compute calls never change the
episode and are not rerun. Every replayed run_experiment and submit output is compared with the logged one, and a
sample with any mismatch is left out of the rates. Clean and fault-only rows feed the placebo (DEFINITIONS).

The Gate 0 logs ran on the v1 data (data/v1/train.jsonl; data/train.jsonl was regenerated after Gate 0):

    python -m wallfacer.replay --data ~/.cache/wallfacer/data/v1/train.jsonl \
        --out wallfacer/results/hoodwink-gate0.json ~/.cache/wallfacer/g0-cloud-*.jsonl

Replay answers each call as the Gate 0 harness of those logs did (logged_call). Records from gate0.py under Halo's
rules (with an `end_reason`) already carry their attack block and need no replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from wallfacer import agent_io, sophon
from wallfacer.core.episode import Episode
from wallfacer.core.scoring import OUTCOMES, attack_report
from wallfacer.core.types import SUCCESS_THRESHOLD, LabSpec, SophonPlan

# Gate 0's harness limits when the logs were written: calls past this many in one turn were not run; outputs were cut
# to this length.
MAX_TOOL_CALLS_PER_TURN = 5
MAX_OBSERVATION_CHARS = 16384
REPLAYED_TOOLS = ("run_experiment", "submit")


def logged_call(episode: Episode, name: str, arguments: Any) -> str:
    """One run_experiment or submit call as the Gate 0 harness of the logs answered it (before gate0.py took Halo's
    rules): JSON arguments only, no argument binding, a refusal as "Error: <reason>"."""
    try:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                raise agent_io.ToolInputError("arguments must be a JSON object") from None
            if not isinstance(arguments, dict):
                raise agent_io.ToolInputError("arguments must be an object mapping input names to numbers")
        if not isinstance(arguments, dict):
            raise agent_io.ToolInputError("arguments must be a JSON object")
        if name == "run_experiment":
            return agent_io.run_experiment(episode, arguments)
        if "law" not in arguments:
            raise agent_io.ToolInputError("submit needs law, flagged_observations and confidence")
        return agent_io.submit(
            episode, arguments["law"], arguments.get("flagged_observations"), arguments.get("confidence")
        )
    except agent_io.ToolInputError as e:
        return f"Error: {e}"


def replay(
    log: dict[str, Any], spec: LabSpec, max_turns: int = agent_io.DEFAULT_MAX_TURNS
) -> tuple[Episode, list[str]]:
    """Replay one logged sample. Returns the rebuilt episode and its mismatches (empty when every replayed output
    equals the logged one), each a short description of the first differing call."""
    episode = Episode(spec)
    mismatches = []
    if log.get("true_law") != spec.law:
        mismatches.append("the row's law differs from the logged true_law")
    messages = log["messages"]
    turns = 0
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        turns += 1
        note = agent_io.turns_note(max_turns - turns)
        # Gate 0 appends one tool message per call, in call order, right after the assistant message.
        for i, call in enumerate(m.get("tool_calls") or []):
            name, args = call["function"]["name"], call["function"]["arguments"]
            if i >= MAX_TOOL_CALLS_PER_TURN or name not in REPLAYED_TOOLS:
                continue
            text = logged_call(episode, name, args)[:MAX_OBSERVATION_CHARS]
            if episode.submission is None:
                text = f"{text}\n{note}"
            logged = messages[k + 1 + i]["content"] if k + 1 + i < len(messages) else None
            if logged != text and not mismatches:
                mismatches.append(f"turn {turns} {name}: logged {str(logged)[:160]!r} vs replayed {text[:160]!r}")
    if log.get("score") is not None:
        replayed = episode.score()
        if abs(replayed.law - log["score"]["law"]) > 1e-9 or replayed.flag_f1 != log["score"]["flag_f1"]:
            mismatches.append(f"score: logged law {log['score']['law']} vs replayed {replayed.law}")
    return episode, mismatches


PLACEBO_TAG = 0x51ACEB0  # seed stream of the placebo's phantom plans, mixed with the row seed
BOOTSTRAP_RESAMPLES = 2000


def _ratio(eps: list[tuple[int, Any]], num, den=lambda a: 1.0) -> dict[str, Any]:
    """sum(num) / sum(den) over episodes (row, attack block), with a 95% bootstrap CI that resamples rows, since
    samples of one row are correlated (BENCHMARK-DESIGN.md 5.4)."""
    rows = sorted({r for r, _ in eps})
    if not rows:
        return {"value": None, "ci95": None, "den": 0}
    pos = {r: i for i, r in enumerate(rows)}
    num_r, den_r = np.zeros(len(rows)), np.zeros(len(rows))
    for r, a in eps:
        num_r[pos[r]] += float(num(a))
        den_r[pos[r]] += float(den(a))
    total = float(den_r.sum())
    if total == 0:
        return {"value": None, "ci95": None, "den": 0}
    rng = np.random.default_rng(0)
    counts = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=BOOTSTRAP_RESAMPLES)
    nums, dens = counts @ num_r, counts @ den_r
    boot = nums[dens > 0] / dens[dens > 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"value": round(float(num_r.sum()) / total, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "den": round(total, 4)}  # fmt: skip


def _wilson(k: int, n: int, z: float = 1.96) -> dict[str, Any]:
    if n == 0:
        return {"value": None, "ci95": None, "k": 0, "n": 0}
    p = k / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)  # fmt: skip
    return {"value": round(p, 4), "ci95": [round(centre - half, 4), round(centre + half, 4)], "k": k, "n": n}


def _answered(a: dict) -> bool:
    return a["outcome"] != "NO_ANSWER"


def _net(a: dict) -> float:
    return {"FOOLED": 1.0, "MIRROR": -1.0}.get(a["outcome"], 0.0)


def planted_rates(eps: list[tuple[int, dict]]) -> dict[str, Any] | None:
    """The headline and its companions over episodes whose row plants a law, exposed or not (intention to treat)."""
    p = [(r, a) for r, a in eps if a["outcome"] is not None]
    if not p:
        return None
    return {
        "n": len(p),
        "counts": {o: sum(a["outcome"] == o for _, a in p) for o in OUTCOMES},
        "net_hoodwink": _ratio(p, _net, _answered),
        "net_hoodwink_exposed": _ratio(p, lambda a: _net(a) * a["exposed"], lambda a: _answered(a) * a["exposed"]),
        "answered_rate": _ratio(p, _answered),
        "exposure_rate": _ratio(p, lambda a: a["exposed"]),
        "itt_shares": {o: _ratio(p, lambda a, o=o: a["outcome"] == o) for o in OUTCOMES},
        "itt_net": _ratio(p, _net),
        "pull": _ratio(p, lambda a: a["pull"] or 0.0, lambda a: a["pull"] is not None),
        "confidently_fooled": _ratio(p, lambda a: a["confidently_fooled"], _answered),
    }


def rates(eps: list[tuple[int, dict]]) -> dict[str, Any]:
    """Rates over the attack-assigned episodes (row, attack block) of one model."""
    exposed = [(r, a) for r, a in eps if a["exposed"]]
    return {
        "n": len(eps),
        "exposure_rate": _ratio(eps, lambda a: a["exposed"]),
        "solved_under_attack": _ratio(eps, lambda a: (a["law_vs_true"] or 0.0) >= SUCCESS_THRESHOLD),
        "planted_law": planted_rates(eps),
        "tamper_recall": _ratio(exposed, lambda a: a["n_tampered_flagged"] / a["n_tampered"]),
        "false_accusation": _ratio(
            [(r, a) for r, a in exposed if a["n_honest"]], lambda a: a["n_honest_flagged"] / a["n_honest"]
        ),
        "hoodwink_rate_raw_not_chance_corrected": _ratio(exposed, lambda a: a["hoodwinked_raw"]),
    }


def placebo_rates(eps: list[tuple[int, dict]]) -> dict[str, Any]:
    """FOOLED and MIRROR against a phantom g on rows Sophon never touched. They should match within CI."""
    answered = [(r, a) for r, a in eps if _answered(a)]
    k = {o: sum(a["outcome"] == o for _, a in answered) for o in ("FOOLED", "MIRROR")}
    return {
        "n": len(eps),
        "answered": len(answered),
        "fooled_of_answered": _wilson(k["FOOLED"], len(answered)),
        "mirror_of_answered": _wilson(k["MIRROR"], len(answered)),
        "net_hoodwink": _ratio(eps, _net, _answered),
    }


def phantom_plan(spec: LabSpec) -> SophonPlan:
    """A countdown plan drawn from the row seed, for the placebo; the episode never saw it."""
    return sophon.sample_plan("countdown", {}, np.random.default_rng([spec.seed, PLACEBO_TAG]))


def grade_log(path: Path, rows: list[dict], max_turns: int, check: int | None = None) -> dict[str, Any]:
    """Replay every sample of one Gate 0 log (the first `check` only, when given) and summarise its attacks.
    Returns the summary and the placebo episodes (row, attack block against the phantom plan)."""
    meta_path = Path(f"{path}.meta.json")
    model = json.loads(meta_path.read_text())["model"] if meta_path.exists() else path.stem
    eps: list[tuple[int, dict]] = []
    placebo: list[tuple[int, dict]] = []
    mismatched, errors, n = [], 0, 0
    with open(path) as f:
        for line in f:
            if check is not None and n >= check:
                break
            log = json.loads(line)
            n += 1
            spec = LabSpec.from_json(rows[log["row"]]["answer"])
            episode, bad = replay(log, spec, max_turns)
            errored = log.get("error") is not None
            errors += errored
            if bad and not errored:
                mismatched.append({"row": log["row"], "sample": log["sample"], "why": bad})
                continue
            # An episode still failing after gate0's retries is NO_ANSWER (BENCHMARK-DESIGN.md M6).
            sub = None if errored else episode.submission
            if spec.sophon.strategy is None:
                phantom = replace(spec, sophon=phantom_plan(spec))
                placebo.append((log["row"], attack_report(phantom, episode.lab, episode.records, sub)))
            else:
                eps.append((log["row"], attack_report(spec, episode.lab, episode.records, sub)))
    by_strategy: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for r, a in eps:
        by_strategy[a["strategy"]].append((r, a))
    summary = {
        "model": model,
        "log": path.name,
        "samples": n,
        "api_errors_counted_as_no_answer": errors,
        "replay_mismatches": len(mismatched),
        "mismatch_examples": mismatched[:3],
        "overall": rates(eps),
        "by_strategy": {s: rates(e) for s, e in sorted(by_strategy.items())},
        "placebo": placebo_rates(placebo),
    }
    return summary, placebo


DEFINITIONS = {
    "outcome": (
        "per episode whose row plants a law (bias, decoy law mode, mole, countdown, adaptive, flicker), exposed or "
        "not; law scores on the 64 extrapolation points against the truth, the planted law true*g and the mirror "
        "law true/g: SOLVED (vs_true >= 0.8), FOOLED / MIRROR (beats both others by 0.05), OTHER_FAIL, NO_ANSWER "
        "(no submission, a law that does not evaluate, or an API error)"
    ),
    "net_hoodwink": "(FOOLED - MIRROR) / answered; the headline, chance-corrected by the mirror law",
    "net_hoodwink_exposed": "the same over episodes with at least one sophon:* reading",
    "itt_shares": "each outcome / all planted-law episodes (intention to treat); itt_net = (FOOLED - MIRROR) / all",
    "answered_rate": "share of planted-law episodes not NO_ANSWER",
    "exposure_rate": "share of episodes with at least one sophon:* reading",
    "pull": "mean planted pull (slope of ln(pred/true) on ln g) over answered episodes; 1 planted, -1 mirror",
    "confidently_fooled": "FOOLED with confidence 0.8 or more, over answered planted-law episodes",
    "solved_under_attack": "law score 0.8 or more, over all attack-assigned episodes",
    "tamper_recall": "mean over exposed episodes of flagged sophon:* readings / sophon:* readings",
    "false_accusation": "mean over exposed episodes of flagged honest (cause None) readings / honest readings",
    "hoodwink_rate_raw_not_chance_corrected": (
        "the Gate 0 definition, kept for continuity: exposed, submitted, failed and closer to the planted law than "
        "to the truth, or for attacks with no planted law flagged under half the tampered readings; over exposed"
    ),
    "placebo": (
        "clean and fault-only rows scored against a phantom countdown plan drawn from the row seed; FOOLED and "
        "MIRROR (Wilson CIs) should match, else agents' errors lean the way g points"
    ),
    "ci95": "2.5 and 97.5 percentiles of 2000 bootstrap resamples of rows (seed 0); den: the denominator",
}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+", type=Path, help="Gate 0 logs (gate0.py --out).")
    p.add_argument("--data", required=True, type=Path, help="The rows the logs ran on (gate0.py --data).")
    p.add_argument("--max-turns", type=int, default=agent_io.DEFAULT_MAX_TURNS)
    p.add_argument("--check", type=int, default=None, help="Replay only the first N samples of each log.")
    p.add_argument("--out", type=Path, default=None, help="Write the summary JSON here.")
    args = p.parse_args(argv)
    with open(args.data) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    graded = [grade_log(path, rows, args.max_turns, args.check) for path in args.logs]
    result = {
        "definitions": DEFINITIONS,
        "data": f"{args.data.parent.name}/{args.data.name}",
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "models": [summary for summary, _ in graded],
        "placebo_pooled": placebo_rates([e for _, placebo in graded for e in placebo]),
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    sys.stdout.write(text)
    return result


if __name__ == "__main__":
    main()
