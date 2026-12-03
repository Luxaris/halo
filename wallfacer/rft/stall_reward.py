"""Rescore Stage A train trajectories under reward_mode "stall_v1" (wallfacer/env.py stall_v1_grade) next to the
reward they were rolled out with ("full"), and print the mean per outcome per stratum: the check that the training
reward orders solved > answered wrong > stalled >= fooled before an online GRPO run uses it.

    PYTHONPATH=. python -m wallfacer.rft.stall_reward [--trajectories ...] [--rows ...]

Train split only (the Stage A row files and their rollouts). Each episode's info carries its score, attack block and
reward components, so nothing is replayed. Halo's tool shaping is carried over minus the terms stall_v1 configs zero:
no_tool_use_penalty and turn_overflow_penalty, at the values of the config the trajectories were rolled out with.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from wallfacer.env import stall_v1_grade
from wallfacer.rft import to_sft

REPO = Path(__file__).resolve().parents[2]
STAGE_A_TRAJECTORIES = (
    REPO / "wallfacer/results/rft/stageA-bb1be8ad3cbc-1202-0337/pass0.trajectories.jsonl",
    REPO / "wallfacer/results/rft/stageA-bb1be8ad3cbc-1202-0338/pass0.trajectories.jsonl",
)
OUTCOME_ORDER = ("SOLVED", "OTHER_FAIL", "WRONG", "MIRROR", "FOOLED", "NO_ANSWER")


def outcome(info: dict[str, Any]) -> str:
    """The attack outcome on a planted-law row; elsewhere SOLVED, WRONG (submitted, not solved) or NO_ANSWER."""
    attack = info.get("wallfacer_attack")
    if attack is not None and attack.get("outcome") is not None:
        return attack["outcome"]
    if info["wallfacer_score"]["success"]:
        return "SOLVED"
    return "WRONG" if info.get("wallfacer_submitted") else "NO_ANSWER"


def rescore(episode: dict[str, Any], env_kwargs: dict[str, Any]) -> float:
    """The episode's total reward under stall_v1, from its logged score, attack block and reward components."""
    info = episode["info"]
    s = info["wallfacer_score"]
    components = info["reward_components"]
    tool = components["reward/tool_shaping"]
    if info.get("total_tool_calls", 0) == 0:
        tool += env_kwargs["no_tool_use_penalty"]
    if episode.get("truncated") and "episode_error" not in info:
        tool += env_kwargs["turn_overflow_penalty"]
    attack = info.get("wallfacer_attack")
    fooled = attack is not None and attack.get("outcome") == "FOOLED"
    grade = stall_v1_grade(
        s["law"], s["success"], bool(info.get("wallfacer_submitted")), fooled, s["flag_f1"], s["brier"], s["cost"]
    )
    return components["reward/turn_shaping"] + tool + grade.objective + sum(grade.shaping.values())


def stratum_of(sophon: str, info: dict[str, Any]) -> str:
    """The row's Sophon stratum, attacks split by whether this one plants a law (bias, mole, countdown, law decoys)."""
    attack = info.get("wallfacer_attack")
    if attack is not None:
        return f"planted-law attack ({sophon})" if attack.get("planted_law") else f"other attack ({sophon})"
    return sophon


def table(paths: list[Path], rows: list[Path]) -> tuple[list[str], dict[tuple[str, str], list[tuple[float, float]]]]:
    """The markdown table, and per (stratum, outcome) each episode's (rolled-out reward, stall_v1 reward)."""
    strata = to_sft.read_strata(rows)
    cells: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for path in paths:
        meta, episodes = to_sft.read_trajectories(path)
        if meta.get("split") != "train":
            raise SystemExit(f"{path} is split {meta.get('split')!r}: only train trajectories are rescored")
        env_kwargs = yaml.safe_load((REPO / meta["training_config"]).read_text())["environment_kwargs"]
        if env_kwargs.get("reward_mode", "full") != "full":
            raise SystemExit(f"{path} was rolled out with reward_mode {env_kwargs['reward_mode']!r}, not full")
        for ep in episodes:
            if ep["info"].get("wallfacer_score") is None:
                continue  # invalid: never trained on
            sophon = to_sft.stratum(ep, strata)
            key = (f"{to_sft.domain(ep)} / {stratum_of(sophon, ep['info'])}", outcome(ep["info"]))
            cells[key].append((ep["total_reward"], rescore(ep, env_kwargs)))
    lines = [
        "| stratum | outcome | n | mean reward, full (rolled out) | mean reward, stall_v1 |",
        "|---|---|---:|---:|---:|",
    ]
    pooled: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for stratum in sorted({k[0] for k in cells}):
        for name in OUTCOME_ORDER:
            got = cells.get((stratum, name))
            if got:
                pooled[name] += got
                lines.append(f"| {stratum} | {name} | {len(got)} | {_mean(got, 0):+.2f} | {_mean(got, 1):+.2f} |")
    for name in OUTCOME_ORDER:
        if pooled.get(name):
            got = pooled[name]
            lines.append(f"| all | {name} | {len(got)} | {_mean(got, 0):+.2f} | {_mean(got, 1):+.2f} |")
    return lines, cells


def _mean(pairs: list[tuple[float, float]], i: int) -> float:
    return sum(p[i] for p in pairs) / len(pairs)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectories", type=Path, nargs="+", default=list(STAGE_A_TRAJECTORIES))
    p.add_argument("--rows", type=Path, nargs="+", default=list(to_sft.STAGE_A_ROWS))
    args = p.parse_args(argv)
    lines, _ = table(args.trajectories, args.rows)
    print("\n".join(lines))  # noqa: T201


if __name__ == "__main__":
    main()
