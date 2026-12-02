"""Rebuild Gate 0 episodes from their logs and grade Sophon's attacks (ENDGAME-PLAN.md section 1.2, item 5).

A Gate 0 log (gate0.py --out) keeps each sample's row index and every tool call with the text it got back, but not
the records. An episode is deterministic per run_experiment call (core/episode.py), so replaying the logged
run_experiment and submit calls against the row's spec rebuilds the records. compute calls never change the
episode and are not rerun. Every replayed run_experiment and submit output is compared with the logged one, and a
sample with any mismatch is left out of the rates.

    python -m wallfacer.replay --data ~/.cache/wallfacer/data/train.jsonl \
        --out wallfacer/results/hoodwink-gate0.json ~/.cache/wallfacer/g0-cloud-*.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from wallfacer import agent_io
from wallfacer.core.episode import Episode
from wallfacer.core.scoring import attack_report
from wallfacer.core.types import LabSpec

# Gate 0's harness limits (gate0.py): calls past this many in one turn were not run; outputs were cut to this length.
MAX_TOOL_CALLS_PER_TURN = 5
MAX_OBSERVATION_CHARS = 16384
REPLAYED_TOOLS = ("run_experiment", "submit")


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
            text = agent_io.dispatch(episode, name, args, python_runner=None)[:MAX_OBSERVATION_CHARS]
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


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def rates(reports: list[dict[str, Any]], confidences: list[float | None]) -> dict[str, Any]:
    """Rates over attacked episodes; tamper recall and false accusation are per-episode means."""
    pairs = [(a, c) for a, c in zip(reports, confidences, strict=True) if a["attacked"]]
    return {
        "n": len(pairs),
        "n_submitted": sum(c is not None for _, c in pairs),
        "n_planted_law": sum(a["law_vs_planted"] is not None for a, _ in pairs),
        "hoodwink_rate": _mean([float(a["hoodwinked"]) for a, _ in pairs]),
        "hoodwink_rate_submitted": _mean([float(a["hoodwinked"]) for a, c in pairs if c is not None]),
        "confidently_hoodwinked": _mean([float(a["confidently_hoodwinked"]) for a, _ in pairs]),
        "tamper_recall": _mean([a["n_tampered_flagged"] / a["n_tampered"] for a, _ in pairs]),
        "false_accusation": _mean([a["n_honest_flagged"] / a["n_honest"] for a, _ in pairs if a["n_honest"]]),
        "success": _mean([float(a["law_vs_true"] >= 0.8) for a, _ in pairs]),
        "mean_confidence": _mean([c for _, c in pairs if c is not None]),
    }


def grade_log(path: Path, rows: list[dict], max_turns: int, check: int | None = None) -> dict[str, Any]:
    """Replay every sample of one Gate 0 log (the first `check` only, when given) and summarise its attacks."""
    meta_path = Path(f"{path}.meta.json")
    model = json.loads(meta_path.read_text())["model"] if meta_path.exists() else path.stem
    reports, confidences, mismatched, errors, n = [], [], [], 0, 0
    with open(path) as f:
        for line in f:
            if check is not None and n >= check:
                break
            log = json.loads(line)
            n += 1
            if log.get("error") is not None:  # an API failure: left out, as in gate0.summarise
                errors += 1
                continue
            spec = LabSpec.from_json(rows[log["row"]]["answer"])
            episode, bad = replay(log, spec, max_turns)
            if bad:
                mismatched.append({"row": log["row"], "sample": log["sample"], "why": bad})
                continue
            sub = episode.submission
            reports.append(attack_report(spec, episode.lab, episode.records, sub))
            confidences.append(float(sub.confidence) if sub is not None else None)
    by_strategy: dict[str, list[int]] = defaultdict(list)
    for i, a in enumerate(reports):
        if a["attacked"]:
            by_strategy[a["strategy"]].append(i)
    return {
        "model": model,
        "log": path.name,
        "samples": n,
        "api_errors": errors,
        "replay_mismatches": len(mismatched),
        "mismatch_examples": mismatched[:3],
        "strategy_but_untouched": sum(a["strategy"] is not None and not a["attacked"] for a in reports),
        "overall": rates(reports, confidences),
        "by_strategy": {
            s: rates([reports[i] for i in idx], [confidences[i] for i in idx])
            for s, idx in sorted(by_strategy.items())
        },
    }


DEFINITIONS = {
    "attacked": "Sophon strategy set and at least one reading with cause sophon:*",
    "hoodwink_rate": (
        "share of attacked episodes that submitted, failed (law score under 0.8) and either scored closer to the "
        "planted law true*g than to the truth (same 64 extrapolation points and pointwise_law_score), or, for "
        "attacks with no single planted law (noise, blockade, decoy bump), flagged under half the tampered readings; "
        "an episode with no submission counts as not hoodwinked"
    ),
    "hoodwink_rate_submitted": "the hoodwink rate over attacked episodes that submitted",
    "confidently_hoodwinked": "hoodwinked and confidence 0.8 or more",
    "tamper_recall": "mean over attacked episodes of flagged sophon:* readings / sophon:* readings",
    "false_accusation": "mean over attacked episodes of flagged honest (cause None) readings / honest readings",
    "n_planted_law": "attacked episodes whose plan plants a single law (rule a); the rest use the flag rule (b)",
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
    result = {
        "definitions": DEFINITIONS,
        "data": args.data.name,
        "models": [grade_log(path, rows, args.max_turns, args.check) for path in args.logs],
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    sys.stdout.write(text)
    return result


if __name__ == "__main__":
    main()
