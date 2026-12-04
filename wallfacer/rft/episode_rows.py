"""Attempt W (whole-episode offline GRPO, fable-next.md section 2 W): fresh train rows to roll out on, and one
offline GRPO row per assistant turn of the rolled-out episodes, each turn carrying its episode's group-relative
advantage.

    python -m wallfacer.rft.episode_rows pick OUT.jsonl [--n 160] [--attacked 0.6] [--seed 0] [--exclude-mix MIX.json ...]
    python -m wallfacer.rft.episode_rows build OUT_DIR TRAJ.jsonl [TRAJ.jsonl ...] --rows ROWS.jsonl [--early-keep 0.3]
        [--late-from 6] [--seed 0] [--budget-tokens N] [--extra-rows GATE_A_ROWS.jsonl ...]

`pick` draws N rows of the frozen train.jsonl ($WALLFACER_DATA, default ~/.cache/wallfacer/data, checked against
wallfacer/data/SHA256SUMS) that neither Stage A (to_sft.STAGE_A_ROWS, the source of Gate A, R1 and R1b) nor the online
smoke mixes (--exclude-mix, train.jsonl indices) used, and whose prompt and answer appear in no dev or test row. Half
are collider and half decay; in each domain an `--attacked` share comes from the Sophon attack strategies (anything but
clean and fault_only) and the rest from clean and fault_only, spread round robin over (strategy, family) cells in a
seeded order. The rows are verbatim train lines, the input of `modal_eval.py --stage-a --rows-file OUT.jsonl:8`.

`build` turns those rollouts (eval_env trajectory files saved with --save_reasoning) into offline GRPO rows:
- Episode reward: stall_v1 (env.stall_v1_grade, the same formula as stall_reward.rescore) from the episode's logged
  score, attack block and reward components, so nothing is replayed. An episode without a score (an invalid one) or
  with a generation error is left out. One change, for training only: a submitted law the eval scorer cannot
  evaluate (core.scoring: unparseable, unknown names, not finite at the extrapolation points) grades as a stall
  (no law, flag or answer credit, the no-answer penalty, a stall's Brier of 1), not as a wrong answer, so the
  rows never reward garbage over a stall.
- Groups: the K episodes of one train row (matched by the first user message). A group with fewer than 2 episodes or
  with every reward equal is dropped. Each episode's advantage is Halo's quantile_norm over its group's rewards
  (halo/trainers/grpo/objective/advantages.py, best_completion_emphasis 0; a Halo-venv test keeps the two equal).
- Turns: every assistant turn to_sft.turn_rows would train (not cut at the token cap, not empty, with reasoning)
  makes one completion, its prompt the conversation before it as the server received it (earlier turns without
  reasoning, as eval.py sends them), the completion the turn with its own reasoning. All turns from `--late-from`
  (6) on are kept, earlier turns with probability `--early-keep` (0.3, a seeded hash of the episode and turn).
- Rows: completions with the same prompt share one row (every episode's turn 1 of a train row); a completion seen
  twice under one prompt is kept once with the mean of its advantages. Each row is Halo's `{prompt, completions,
  rewards, tools}` (rewards: each completion's episode reward, a record only) plus `advantages` (used verbatim by
  wallfacer/rft/offline_grpo_adv.py) and `group_size` (the K of its episode group, so a turn weighs 1/K in the loss
  as in trajectory-level GRPO). A completion with advantage 0 carries no gradient and is left out.
- `--budget-tokens`: the training forward is one prompt + completion per completion; if the estimate (characters /
  to_sft-compatible 2.4 per token, modal_sft.py's planning figure) exceeds it, completions are dropped at random
  (seeded) until it fits.
- `--extra-rows`: scored offline GRPO groups from branch.py (the Gate A rows) appended as they are, with `advantages`
  and `group_size` null, so Halo computes their advantages from their rewards as it always does.
OUT_DIR gets rows.jsonl and build.report.json (counts, reward and advantage spread, the dropped turns by reason).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scipy import stats

from wallfacer.core import scoring
from wallfacer.core.types import LabSpec
from wallfacer.rft import branch, to_sft

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("WALLFACER_DATA", "~/.cache/wallfacer/data")).expanduser()
UNATTACKED = ("clean", "fault_only")
DOMAINS = ("collider", "decay")
CHARS_PER_TOKEN = 2.4  # modal_sft.py PLAN_CHARS_PER_TOKEN
# env.py stall_v1_grade terms, mirrored in branch.py (test_reward_weights_match_the_env keeps them equal).
STALL = {
    "flag_f1": branch.FLAG_F1_WEIGHT,
    "brier": branch.BRIER_WEIGHT,
    "cost": branch.COST_WEIGHT,
    "solved": branch.STALL_SOLVED_BONUS,
    "fooled": branch.STALL_FOOLED_PENALTY,
    "no_answer": branch.STALL_NO_ANSWER_PENALTY,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _head_sums() -> dict[str, str]:
    sums = {}
    for line in (REPO / "wallfacer/data/SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip()] = digest
    return sums


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line.strip()]


def pick_rows(
    train: Path,
    held_out: list[Path],
    used_prompts: set[str],
    used_indices: set[int],
    *,
    n: int,
    attacked: float,
    seed: int,
) -> tuple[list[str], dict[str, Any]]:
    """The picked train lines (verbatim, in train file order) and a report (module docstring, `pick`)."""
    if n % len(DOMAINS):
        raise ValueError(f"n must split evenly over {DOMAINS}")
    banned: set[str] = set()
    for path in held_out:
        for line in _lines(path):
            row = json.loads(line)
            banned.update((row["prompt"], row["answer"]))
    lines = _lines(train)
    free: dict[tuple[str, bool], list[int]] = defaultdict(list)
    excluded: Counter = Counter()
    for i, line in enumerate(lines):
        row = json.loads(line)
        if row.get("split") != "train":
            raise ValueError(f"{train}:{i + 1} is not a train row")
        if row["prompt"] in banned or row["answer"] in banned:
            raise ValueError(f"{train}:{i + 1} shares its prompt or answer with a dev or test row")
        if i in used_indices or row["prompt"] in used_prompts:
            excluded["used by Stage A or the online smoke"] += 1
            continue
        free[(row["domain"], row["sophon"] not in UNATTACKED)].append(i)
    rng = random.Random(seed)
    per_domain = n // len(DOMAINS)
    picked: list[int] = []
    for domain in DOMAINS:
        n_attacked = round(per_domain * attacked)
        for is_attacked, quota in ((True, n_attacked), (False, per_domain - n_attacked)):
            cells: dict[tuple[str, str], list[int]] = defaultdict(list)
            for i in free[(domain, is_attacked)]:
                row = json.loads(lines[i])
                cells[(row["sophon"], row["family"])].append(i)
            order = sorted(cells)
            rng.shuffle(order)
            for key in order:
                rng.shuffle(cells[key])
            got: list[int] = []
            while len(got) < quota and any(cells.values()):
                for key in order:
                    if cells[key] and len(got) < quota:
                        got.append(cells[key].pop())
            if len(got) < quota:
                raise ValueError(f"only {len(got)} free {domain} rows (attacked={is_attacked}), {quota} wanted")
            picked += got
    out = [lines[i] for i in sorted(picked)]
    rows = [json.loads(line) for line in out]
    report = {
        "train": str(train),
        "train_sha256": _sha256(train),
        "seed": seed,
        "rows": len(out),
        "train_indices": sorted(picked),
        "attacked": sum(r["sophon"] not in UNATTACKED for r in rows),
        "by_domain_sophon": dict(sorted(Counter(f"{r['domain']}/{r['sophon']}" for r in rows).items())),
        "by_family": dict(sorted(Counter(r["family"] for r in rows).items())),
        "excluded": dict(excluded),
        "checked_against": [str(p) for p in held_out],
    }
    return out, report


def submitted_law(episode: dict[str, Any]) -> str | None:
    """The law of the episode's last submit call (the env refuses an unparseable submit and the model may retry, so
    the last one is the one that counted); None without one."""
    for message in reversed(episode["messages"]):
        for tool_call in message.get("tool_calls") or []:
            if tool_call["function"]["name"] == "submit":
                try:
                    law = json.loads(tool_call["function"]["arguments"]).get("law")
                except (json.JSONDecodeError, AttributeError):
                    return None
                return law if isinstance(law, str) else None
    return None


def law_evaluable(spec: LabSpec, law: str | None) -> bool:
    """Whether the eval scorer can evaluate the law at the extrapolation points (core.scoring._predict not None)."""
    return scoring._predict(spec, law, scoring.region_points(spec, "extrap")) is not None  # noqa: SLF001


def episode_reward(episode: dict[str, Any], env_kwargs: dict[str, Any], spec: LabSpec | None = None) -> float:
    """stall_v1 total reward of a logged episode: stall_reward.rescore's formula without importing Halo. With the
    row's `spec`, a submitted law the scorer cannot evaluate grades as a stall (module docstring)."""
    info = episode["info"]
    s = info["wallfacer_score"]
    components = info["reward_components"]
    tool = components["reward/tool_shaping"]
    if info.get("total_tool_calls", 0) == 0:
        tool += env_kwargs["no_tool_use_penalty"]
    if episode.get("truncated") and "episode_error" not in info:
        tool += env_kwargs["turn_overflow_penalty"]
    fooled = (info.get("wallfacer_attack") or {}).get("outcome") == "FOOLED"
    submitted = bool(info.get("wallfacer_submitted"))
    brier = s["brier"]
    if submitted and spec is not None and not law_evaluable(spec, submitted_law(episode)):
        submitted, fooled, brier = False, False, 1.0
    grade = (
        (s["law"] if submitted and not fooled else 0.0)
        + (STALL["solved"] if s["success"] else 0.0)
        + (STALL["flag_f1"] * s["flag_f1"] if submitted else 0.0)
        - STALL["brier"] * brier
        - (STALL["cost"] * s["cost"] if s["success"] else 0.0)
        - (STALL["fooled"] if fooled else 0.0)
        - (0.0 if submitted else STALL["no_answer"])
    )
    return components["reward/turn_shaping"] + tool + grade


def quantile_norm(rewards: list[float]) -> list[float]:
    """Halo's quantile_norm group advantages (best_completion_emphasis 0, clipped to [-10, 10])."""
    uniform = (stats.rankdata(rewards) - 0.5) / len(rewards)
    return [float(min(10.0, max(-10.0, a))) for a in stats.norm.ppf(uniform)]


def _keep_early(key: str, seed: int, share: float) -> bool:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < share


def _env_kwargs(meta: dict[str, Any]) -> dict[str, Any]:
    import yaml  # noqa: PLC0415 - only here

    kwargs = yaml.safe_load((REPO / meta["training_config"]).read_text())["environment_kwargs"]
    if kwargs.get("reward_mode", "full") != "full":
        raise ValueError(f"rolled out with reward_mode {kwargs['reward_mode']!r}; stall_v1 rescoring expects full")
    return kwargs


def _outcome(info: dict[str, Any]) -> str:
    attack = info.get("wallfacer_attack")
    if attack is not None and attack.get("outcome") is not None:
        return attack["outcome"]
    if info["wallfacer_score"]["success"]:
        return "SOLVED"
    return "WRONG" if info.get("wallfacer_submitted") else "NO_ANSWER"


def _chars(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(messages, ensure_ascii=False))


def build_rows(
    paths: list[Path],
    row_paths: list[Path],
    *,
    early_keep: float = 0.3,
    late_from: int = 6,
    seed: int = 0,
    budget_tokens: int | None = None,
    env_kwargs: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-turn rows with precomputed advantages and a report (module docstring, `build`). `env_kwargs` overrides the
    rollout config's environment_kwargs (tests)."""
    strata = to_sft.read_strata(row_paths)
    specs = {
        row["prompt"]: LabSpec.from_json(row["answer"])
        for path in row_paths
        for row in map(json.loads, filter(str.strip, Path(path).read_text().splitlines()))
    }
    groups: dict[str, list[tuple[str, dict[str, Any], float, str]]] = defaultdict(list)
    counts: Counter = Counter()
    outcomes: Counter = Counter()
    for path in paths:
        meta, episodes = to_sft.read_trajectories(path)
        if meta.get("split") != "train":
            raise ValueError(f"{path}: a {meta.get('split')!r} split rollout; W trains on train rollouts only")
        kwargs = env_kwargs if env_kwargs is not None else _env_kwargs(meta)
        tools = json.dumps(meta["tools"], ensure_ascii=False)
        for episode in episodes:
            counts["episodes"] += 1
            info = episode.get("info") or {}
            if not episode.get("messages") or info.get("wallfacer_score") is None:
                counts["episodes without a score (left out)"] += 1
                continue
            if episode.get("generation_error"):
                counts["episodes with a generation error (left out)"] += 1
                continue
            if episode.get("reasoning_effort") is not None:
                raise ValueError(f"{path}: episode {episode.get('index')} ran at a reasoning_effort; rows carry none")
            to_sft.stratum(episode, strata)  # refuses an episode of no listed row
            prompt = next(m["content"] for m in episode["messages"] if m["role"] == "user")
            key = f"{Path(path).parent.name}#{episode.get('index')}.{episode.get('sample_index', 0)}"
            spec = specs[prompt]
            if info.get("wallfacer_submitted") and not law_evaluable(spec, submitted_law(episode)):
                counts["submitted a law the scorer cannot evaluate (graded as a stall)"] += 1
            groups[prompt].append((key, episode, episode_reward(episode, kwargs, spec), tools))
            outcomes[_outcome(info)] += 1
    completions: dict[str, dict[str, Any]] = {}
    turn_counts: Counter = Counter()
    skipped: Counter = Counter()
    rewards_all: list[float] = []
    for members in groups.values():
        rewards = [r for _, _, r, _ in members]
        if len(members) < 2 or max(rewards) == min(rewards):
            counts["groups with one reward or one episode (left out)"] += 1
            continue
        counts["groups"] += 1
        rewards_all += rewards
        for (key, episode, reward, tools), advantage in zip(members, quantile_norm(rewards), strict=True):
            if advantage == 0.0:
                skipped["episode advantage 0"] += 1
                continue
            history: list[dict[str, Any]] = []
            turn = 0
            for message in episode["messages"]:
                seen = to_sft.engine_message(message)
                if message["role"] == "assistant":
                    turn += 1
                    why = to_sft.trainable_turn(message)
                    if why is None and to_sft.reasoning(message) is None:
                        why = "no reasoning"
                    if why is None and turn < late_from and not _keep_early(f"{key}:{turn}", seed, early_keep):
                        why = f"turn {late_from - 1} or earlier, not sampled"
                    if why is None:
                        completion = {**seen, "reasoning_content": to_sft.reasoning(message)}
                        prompt_rows = [branch._row_message(m) for m in history]  # noqa: SLF001
                        row_key = json.dumps(prompt_rows, ensure_ascii=False, sort_keys=True)
                        entry = completions.setdefault(
                            row_key, {"prompt": prompt_rows, "tools": tools, "group_size": len(members), "turns": {}}
                        )
                        done = entry["turns"].setdefault(
                            json.dumps(branch._row_message(completion), ensure_ascii=False, sort_keys=True),  # noqa: SLF001
                            {
                                "message": branch._row_message(completion),
                                "advantages": [],
                                "rewards": [],
                                "turn": turn,
                            },  # noqa: SLF001
                        )
                        done["advantages"].append(advantage)
                        done["rewards"].append(reward)
                        turn_counts[turn] += 1
                    else:
                        skipped[why] += 1
                history.append(seen)
    duplicates = sum(len(t["advantages"]) - 1 for e in completions.values() for t in e["turns"].values())
    items, cancelled = [], 0
    for row_key, entry in completions.items():
        for c_key, t in entry["turns"].items():
            t["advantage"] = sum(t["advantages"]) / len(t["advantages"])
            if abs(t["advantage"]) < 1e-9:  # the same turn in better and worse episodes: no net gradient
                cancelled += 1
            else:
                items.append((row_key, c_key))

    def cost(row_key: str, c_key: str) -> int:
        entry = completions[row_key]
        return round((len(row_key) + len(entry["tools"]) + len(c_key)) / CHARS_PER_TOKEN)

    tokens = sum(cost(*item) for item in items)
    dropped_for_budget = 0
    if budget_tokens is not None and tokens > budget_tokens:
        rng = random.Random(seed)
        rng.shuffle(items)
        while items and tokens > budget_tokens:
            tokens -= cost(*items.pop())
            dropped_for_budget += 1
    kept = set(items)
    rows: list[dict[str, Any]] = []
    advantages_all: list[float] = []
    for row_key, entry in completions.items():
        turns = [t for c_key, t in entry["turns"].items() if (row_key, c_key) in kept]
        if not turns:
            continue
        advantages = [t["advantage"] for t in turns]
        advantages_all += advantages
        rows.append(
            {
                "prompt": entry["prompt"],
                "completions": [[t["message"]] for t in turns],
                "rewards": [sum(t["rewards"]) / len(t["rewards"]) for t in turns],
                "tools": entry["tools"],
                "advantages": advantages,
                "group_size": entry["group_size"],
            }
        )
    report = {
        "files": [str(p) for p in paths],
        "early_keep": early_keep,
        "late_from": late_from,
        "seed": seed,
        **dict(counts),
        "episode_outcomes": dict(outcomes),
        "rows": len(rows),
        "completions": sum(len(r["completions"]) for r in rows),
        "duplicate_completions_merged": duplicates,
        "merged_completions_with_advantage_0 (left out)": cancelled,
        "completions_by_turn": dict(sorted(turn_counts.items())),
        "turns_left_out": dict(skipped),
        "dropped_for_budget": dropped_for_budget,
        "budget_tokens": budget_tokens,
        "plan_tokens": tokens,
        "episode_reward_mean": round(sum(rewards_all) / len(rewards_all), 4) if rewards_all else None,
        "positive_advantage_share": round(sum(a > 0 for a in advantages_all) / len(advantages_all), 4)
        if advantages_all
        else None,
    }
    return rows, report


def extra_rows(paths: list[Path]) -> list[dict[str, Any]]:
    """branch.py's scored groups with null advantages and group_size: Halo computes theirs from the rewards."""
    out = []
    for path in paths:
        for row in branch.read_jsonl(path):
            if set(row) != {"prompt", "completions", "rewards", "tools"}:
                raise ValueError(f"{path}: not a branch.py {{prompt, completions, rewards, tools}} row")
            out.append({**row, "advantages": None, "group_size": None})
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    k = sub.add_parser("pick", help="Fresh train rows to roll out on.")
    k.add_argument("out", type=Path, help="Picked train rows (.jsonl); the report goes next to it (.report.json).")
    k.add_argument("--n", type=int, default=160)
    k.add_argument("--attacked", type=float, default=0.6, help="Share of attacked rows per domain.")
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--exclude-mix", type=Path, nargs="*", default=[], help="Online-smoke mix.json files.")
    b = sub.add_parser("build", help="Per-turn offline GRPO rows from full-episode rollouts.")
    b.add_argument("out_dir", type=Path)
    b.add_argument("trajectories", type=Path, nargs="+")
    b.add_argument("--rows", type=Path, nargs="+", required=True, help="The row files the episodes were rolled on.")
    b.add_argument("--early-keep", type=float, default=0.3)
    b.add_argument("--late-from", type=int, default=6)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--budget-tokens", type=int, default=None)
    b.add_argument("--extra-rows", type=Path, nargs="*", default=[], help="branch.py groups appended (Gate A rows).")
    args = p.parse_args(argv)
    if args.command == "pick":
        train = DATA / "train.jsonl"
        sums = _head_sums()
        for name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
            if _sha256(DATA / name) != sums.get(name):
                raise SystemExit(f"{DATA / name} does not match wallfacer/data/SHA256SUMS")
        used_prompts = {json.loads(line)["prompt"] for path in to_sft.STAGE_A_ROWS for line in _lines(path)}
        used_indices: set[int] = set()
        for mix in args.exclude_mix:
            blob = json.loads(mix.read_text())
            if blob["train_sha256"] != sums["train.jsonl"]:
                raise SystemExit(f"{mix} indexes another train.jsonl")
            used_indices.update(blob["rows"])
        lines, report = pick_rows(
            train,
            [DATA / "dev.jsonl", DATA / "test.jsonl"],
            used_prompts,
            used_indices,
            n=args.n,
            attacked=args.attacked,
            seed=args.seed,
        )
        report["excluded_mixes"] = [str(m) for m in args.exclude_mix]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(f"{line}\n" for line in lines))
        args.out.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    else:
        rows, report = build_rows(
            args.trajectories,
            args.rows,
            early_keep=args.early_keep,
            late_from=args.late_from,
            seed=args.seed,
            budget_tokens=args.budget_tokens,
        )
        extra = extra_rows(args.extra_rows)
        report["extra_rows"] = {"files": [str(p) for p in args.extra_rows], "groups": len(extra)}
        branch.write_jsonl(args.out_dir / "rows.jsonl", rows + extra)
        (args.out_dir / "build.report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "train_indices"}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
