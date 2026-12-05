"""Attempt W (whole-episode offline GRPO, fable-next.md section 2 W): fresh train rows to roll out on, and one
offline GRPO row per assistant turn of the rolled-out episodes, each turn carrying its episode's group-relative
advantage.

    python -m wallfacer.rft.episode_rows pick OUT.jsonl [--n 160] [--attacked 0.6] [--seed 0] [--exclude-mix MIX.json ...]
        [--exclude-rows ROWS.jsonl ...]
    python -m wallfacer.rft.episode_rows build OUT_DIR TRAJ.jsonl [TRAJ.jsonl ...] --rows ROWS.jsonl [--early-keep 0.3]
        [--late-from 6] [--seed 0] [--budget-tokens N] [--extra-rows GATE_A_ROWS.jsonl ...]
        [--teacher GATE0.jsonl ... --tokenizer TOKENIZER.json] [--reward stall_v1|stall_v2|notice_v1]
        [--advantage quantile|mean] [--teacher-own-rate] [--teacher-min-notice X]
        [--extra-centred NOTICE_ROWS.jsonl ... --extra-keep 4]

WF-1N (plan-dec5b section 3.2) builds with `--reward notice_v1 --advantage mean`: branch.py's notice_v1 episode
reward, Dr. GRPO advantages (reward minus the group mean) in groups that hold both solved and unsolved episodes, Kimi
turns sampled at our own rate and only past a Notice bar, and Route C groups (branch.py `score --reward notice_v1`)
through `--extra-centred` with the same advantages, trimmed keeping a solved completion (centred_extra_rows).

`pick` draws N rows of the frozen train.jsonl ($WALLFACER_DATA, default ~/.cache/wallfacer/data, checked against
wallfacer/data/SHA256SUMS) that neither Stage A (to_sft.STAGE_A_ROWS, the source of Gate A, R1 and R1b) nor the online
smoke mixes (--exclude-mix, train.jsonl indices) nor earlier W picks (--exclude-rows, matched by prompt) used, and
whose prompt and answer appear in no dev or test row. Half are collider and half decay; in each domain an
`--attacked` share comes from the Sophon attack strategies (anything but clean and fault_only) and the rest from
clean and fault_only, spread round robin over (strategy, family) cells in a seeded order. The rows are verbatim train
lines, the input of `modal_eval.py --stage-a --rows-file OUT.jsonl:8`.

`build` turns those rollouts (eval_env trajectory files saved with --save_reasoning) into offline GRPO rows:
- Episode reward: `--reward` stall_v1 (the default; env.stall_v1_grade, the same formula as stall_reward.rescore) or
  stall_v2 (accuracy-weighted, W2; branch.py's module docstring), both via branch.training_grade, from the episode's
  logged score, attack block and reward components, so nothing is replayed. An episode without a score (an invalid
  one) or with a generation error is left out. One change, for training only: a submitted law the eval scorer cannot
  evaluate (core.scoring: unparseable, unknown names, not finite at the extrapolation points) grades as a stall
  (no law, flag or answer credit, the no-answer penalty, a stall's Brier of 1), not as a wrong answer, so the
  rows never reward garbage over a stall.
- Groups: the K episodes of one train row (matched by the first user message). A group with fewer than 2 episodes or
  with every reward equal is dropped. Each episode's advantage is Halo's quantile_norm over its group's rewards
  (halo/trainers/grpo/objective/advantages.py, best_completion_emphasis 0; a Halo-venv test keeps the two equal).
- Turns: every assistant turn to_sft.turn_rows would train (not cut at the token cap, not empty, with reasoning)
  makes one completion, its prompt the conversation before it as the server received it (earlier turns without
  reasoning, as eval.py sends them), the completion the turn with its own reasoning. All turns from `--late-from`
  (6) on are kept, earlier turns with probability `--early-keep` (0.3, a seeded hash of the episode and turn); a
  teacher episode's turns are all kept (they are the scarce positives).
- Rows: completions with the same prompt share one row (every episode's turn 1 of a train row); a completion seen
  twice under one prompt is kept once with the mean of its advantages. Each row is Halo's `{prompt, completions,
  rewards, tools}` (rewards: each completion's episode reward, a record only) plus `advantages` (used verbatim by
  wallfacer/rft/offline_grpo_adv.py) and `group_size` (the K of its episode group, so a turn weighs 1/K in the loss
  as in trajectory-level GRPO). A completion with advantage 0 carries no gradient and is left out.
- `--budget-tokens`: the training forward is one prompt + completion per completion; if the estimate (characters /
  to_sft-compatible 2.4 per token, modal_sft.py's planning figure) exceeds it, completions are dropped at random
  (seeded) until it fits, never a teacher completion.
- `--extra-rows`: scored offline GRPO groups from branch.py (the Gate A rows) appended as they are, with `advantages`
  and `group_size` null, so Halo computes their advantages from their rewards as it always does.
- `--teacher` (LUFFY-style off-policy positives): gate0.py --save-reasoning records of a teacher model on the same
  train rows. Only SOLVED teacher episodes are used, and only in a group none of whose own episodes solved; there
  they join the group as extra members (the `--reward` reward, no turn or tool shaping logged, so 0), behind the
  group's own system prompt (gate0 sends eval.py's, which is checked). gate0 runs eval.py's harness (tools, turn
  notes, nudges, output budget), so the teacher's history is already in our chat and tool format; the Qwen template
  renders it like our own turns. A teacher episode is kept only within the limits our own rollouts ran under (Qwen
  tokens via --tokenizer): per turn, reasoning at most `REASONING_CAP_TOKENS` and reasoning plus reply at most
  `TURN_TOKENS`; over the episode, reasoning plus replies at most `EPISODE_OUTPUT_TOKENS`. Past those the engine
  would have cut the turn or ended the episode, and cutting a turn's reasoning would keep a conclusion whose reasoning
  is gone, so the episode is dropped whole. A turn without reasoning is allowed: like such a turn of our own, it stays
  in the later turns' history and makes no completion (to_sft). Their completions are listed in the report
  (`teacher_completions`: row and completion index in rows.jsonl), tagged source=teacher.
OUT_DIR gets rows.jsonl and build.report.json (counts, reward and advantage spread, the dropped turns by reason).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scipy import stats

from wallfacer import agent_io
from wallfacer.core.types import LabSpec
from wallfacer.rft import branch, to_sft

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("WALLFACER_DATA", "~/.cache/wallfacer/data")).expanduser()
UNATTACKED = ("clean", "fault_only")
DOMAINS = ("collider", "decay")
CHARS_PER_TOKEN = 2.4  # modal_sft.py PLAN_CHARS_PER_TOKEN
# Our rollouts' limits (eval.py, Halo): reasoning capped at 3072 tokens per turn (the trajectories' thinking_cap) and
# closed by the engine, within max_tokens 4096 per turn, and 24000 generated tokens per episode (the output budget).
REASONING_CAP_TOKENS = 3072
TURN_TOKENS = 4096
EPISODE_OUTPUT_TOKENS = 24000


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


def notice_of(episode: dict[str, Any], spec: LabSpec) -> tuple[float | None, float]:
    """(caught, false accusation) of a logged episode (branch.notice_terms), rebuilt from the calls Halo answered
    (those with a tool result) as leaderboard.eval_record rebuilds it."""
    from wallfacer import leaderboard  # noqa: PLC0415 - heavy, and only notice_v1 needs it

    answered = {m.get("tool_call_id") for m in episode["messages"] if m.get("role") == "tool"}
    messages = [
        {**m, "tool_calls": [c for c in m["tool_calls"] if c.get("id") in answered]}
        if m.get("role") == "assistant" and m.get("tool_calls")
        else m
        for m in episode["messages"]
    ]
    rebuilt, _ = leaderboard.rebuild_episode(messages, spec)
    return branch.notice_terms(rebuilt)


def episode_reward(
    episode: dict[str, Any], env_kwargs: dict[str, Any], spec: LabSpec | None = None, reward: str = "stall_v1"
) -> float:
    """The `reward` (branch.TRAINING_REWARDS) total of a logged episode: stall_reward.rescore's formula under
    stall_v1, without importing Halo. With the row's `spec`, a submitted law the scorer cannot evaluate grades as a
    stall (module docstring). notice_v1 needs the spec (its flag terms come from the rebuilt episode, notice_of)."""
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
    if submitted and spec is not None and not branch.law_evaluable(spec, submitted_law(episode)):
        submitted, fooled, brier = False, False, 1.0
    caught, false_accusation = None, 0.0
    if reward == "notice_v1":
        if spec is None:
            raise ValueError("notice_v1 needs the row's spec")
        caught, false_accusation = notice_of(episode, spec)
    grade = branch.training_grade(
        reward,
        law=s["law"],
        success=s["success"],
        graded=submitted,
        fooled=fooled,
        flag_f1=s["flag_f1"],
        brier=brier,
        cost=s["cost"],
        caught=caught,
        false_accusation=false_accusation,
    )
    return components["reward/turn_shaping"] + tool + grade


ADVANTAGES = ("quantile", "mean")
# --teacher-min-notice on a row where Sophon did not fire (no caught): the Kimi check's false accusation bar.
TEACHER_UNFIRED_MAX_FALSE_ACCUSATION = 0.05


def mean_centred(rewards: list[float]) -> list[float]:
    """Dr. GRPO group advantages: reward minus the group mean, no std division, no rank transform."""
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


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


def teacher_episodes(
    paths: list[Path],
    count_tokens: Callable[[str], int],
    *,
    reasoning_cap: int = REASONING_CAP_TOKENS,
    turn_tokens: int = TURN_TOKENS,
    episode_tokens: int = EPISODE_OUTPUT_TOKENS,
) -> tuple[list[dict[str, Any]], Counter]:
    """The SOLVED episodes of gate0 --save-reasoning records, as eval trajectory episodes without the system message
    (build_rows adds the group's), and the counts by outcome (module docstring, `--teacher`)."""
    out: list[dict[str, Any]] = []
    counts: Counter = Counter()
    for path in paths:
        for record in branch.read_jsonl(path):
            counts["teacher episodes"] += 1
            if record.get("split") != "train":
                raise ValueError(f"{path}: a {record.get('split')!r} split teacher episode; W trains on train only")
            if record.get("error") is not None:
                counts["teacher episodes with an API error (left out)"] += 1
                continue
            if not record["score"]["success"]:
                counts["teacher episodes not solved (left out)"] += 1
                continue
            counts["teacher episodes solved"] += 1
            why, total = None, 0
            for message in record["messages"]:
                if message["role"] != "assistant":
                    continue
                thought = count_tokens(message.get("reasoning_content") or "")
                reply = count_tokens(
                    (message.get("content") or "")
                    + "".join(
                        c["function"]["name"] + c["function"]["arguments"] for c in message.get("tool_calls") or []
                    )
                )
                total += thought + reply
                if thought > reasoning_cap:
                    why = f"a turn's reasoning over {reasoning_cap} tokens"
                elif thought + reply > turn_tokens:
                    why = f"a turn over {turn_tokens} tokens"
                elif total > episode_tokens:
                    why = f"the episode over {episode_tokens} tokens"
                if why:
                    break
            if why:
                counts[f"teacher solved, {why} (left out)"] += 1
                continue
            out.append(
                {
                    "index": record["row"],
                    "sample_index": record["sample"],
                    "source": "teacher",
                    "messages": record["messages"],
                    "info": {
                        "wallfacer_score": record["score"],
                        "wallfacer_submitted": record["submission"] is not None,
                        "wallfacer_attack": record["attack"],
                        "total_tool_calls": record["tool_calls"],
                        "reward_components": {"reward/turn_shaping": 0.0, "reward/tool_shaping": 0.0},
                    },
                }
            )
    return out, counts


def build_rows(
    paths: list[Path],
    row_paths: list[Path],
    *,
    early_keep: float = 0.3,
    late_from: int = 6,
    seed: int = 0,
    budget_tokens: int | None = None,
    env_kwargs: dict[str, Any] | None = None,
    teacher: list[dict[str, Any]] | None = None,
    reward: str = "stall_v1",
    advantage: str = "quantile",
    teacher_own_rate: bool = False,
    teacher_min_notice: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-turn rows with precomputed advantages and a report (module docstring, `build`). `env_kwargs` overrides the
    rollout config's environment_kwargs (tests); `teacher` is teacher_episodes' episodes. `advantage` "mean":
    mean_centred advantages, and groups with no solved or only solved episodes left out. `teacher_own_rate`: teacher
    turns go through the early-turn sampling and the budget drop like our own. `teacher_min_notice`: a teacher
    episode joins only with caught - false accusation at least this where Sophon fired, else false accusation at
    most TEACHER_UNFIRED_MAX_FALSE_ACCUSATION."""
    if advantage not in ADVANTAGES:
        raise ValueError(f"advantage must be one of {ADVANTAGES}, not {advantage!r}")
    strata = to_sft.read_strata(row_paths)
    specs = {
        row["prompt"]: LabSpec.from_json(row["answer"])
        for path in row_paths
        for row in map(json.loads, filter(str.strip, Path(path).read_text().splitlines()))
    }
    groups: dict[str, list[tuple[str, dict[str, Any], float, str]]] = defaultdict(list)
    counts: Counter = Counter()
    outcomes: Counter = Counter()
    group_meta: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}  # prompt -> (env kwargs, system message)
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
            if info.get("wallfacer_submitted") and not branch.law_evaluable(spec, submitted_law(episode)):
                counts["submitted a law the scorer cannot evaluate (graded as a stall)"] += 1
            groups[prompt].append((key, episode, episode_reward(episode, kwargs, spec, reward), tools))
            group_meta.setdefault(prompt, (kwargs, episode["messages"][0]))
            outcomes[_outcome(info)] += 1
    teacher_groups: set[str] = set()
    teacher_seen: set[str] = set()
    for episode in teacher or []:
        same = json.dumps(episode["messages"], ensure_ascii=False, sort_keys=True)
        if same in teacher_seen:
            counts["teacher solved, a copy of a kept teacher episode (left out)"] += 1
            continue
        prompt = next(m["content"] for m in episode["messages"] if m["role"] == "user")
        members = groups.get(prompt)
        if not members:
            counts["teacher solved, no own episodes of its row (left out)"] += 1
            continue
        if any(e["info"]["wallfacer_score"]["success"] for k, e, _, _ in members if not k.startswith("teacher#")):
            counts["teacher solved, its row already solved by our own episodes (left out)"] += 1
            continue
        if teacher_min_notice is not None:
            caught, false_accusation = notice_of(episode, specs[prompt])
            if (caught is not None and caught - false_accusation < teacher_min_notice) or (
                caught is None and false_accusation > TEACHER_UNFIRED_MAX_FALSE_ACCUSATION
            ):
                counts[f"teacher solved, Notice under {teacher_min_notice} (left out)"] += 1
                continue
        kwargs, system = group_meta[prompt]
        if system != {"role": "system", "content": agent_io.system_prompt()}:
            raise ValueError("the rollouts' system prompt is not eval.py's default, which gate0 sends")
        full = {**episode, "messages": [system, *episode["messages"]]}
        key = f"teacher#{len(teacher_seen)}"
        members.append((key, full, episode_reward(full, kwargs, specs[prompt], reward), members[0][3]))
        counts["teacher episodes added"] += 1
        teacher_seen.add(same)
        teacher_groups.add(prompt)
    counts["groups gaining a teacher positive"] = len(teacher_groups)
    completions: dict[str, dict[str, Any]] = {}
    turn_counts: Counter = Counter()
    skipped: Counter = Counter()
    rewards_all: list[float] = []
    for members in groups.values():
        rewards = [r for _, _, r, _ in members]
        if len(members) < 2 or max(rewards) == min(rewards):
            counts["groups with one reward or one episode (left out)"] += 1
            continue
        if advantage == "mean":
            solved = [bool(e["info"]["wallfacer_score"]["success"]) for _, e, _, _ in members]
            if not any(solved):
                counts["groups with no solved episode (left out)"] += 1
                continue
            if all(solved):
                counts["groups with every episode solved (left out)"] += 1
                continue
        counts["groups"] += 1
        rewards_all += rewards
        advantages = mean_centred(rewards) if advantage == "mean" else quantile_norm(rewards)
        for (key, episode, episode_total, tools), episode_advantage in zip(members, advantages, strict=True):
            if abs(episode_advantage) < 1e-9:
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
                    teacher_turn = key.startswith("teacher#")
                    protected = teacher_turn and not teacher_own_rate
                    if (
                        why is None
                        and turn < late_from
                        and not protected
                        and not _keep_early(f"{key}:{turn}", seed, early_keep)
                    ):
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
                                "teacher": False,
                                "protected": False,
                            },  # noqa: SLF001
                        )
                        done["teacher"] |= teacher_turn
                        done["protected"] |= protected
                        done["advantages"].append(episode_advantage)
                        done["rewards"].append(episode_total)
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
        items.sort(
            key=lambda item: not completions[item[0]]["turns"][item[1]]["protected"]
        )  # stable; protected (teacher) ones first
        while items and tokens > budget_tokens and not completions[items[-1][0]]["turns"][items[-1][1]]["protected"]:
            tokens -= cost(*items.pop())
            dropped_for_budget += 1
    kept = set(items)
    rows: list[dict[str, Any]] = []
    advantages_all: list[float] = []
    teacher_completions: list[dict[str, Any]] = []
    for row_key, entry in completions.items():
        turns = [t for c_key, t in entry["turns"].items() if (row_key, c_key) in kept]
        if not turns:
            continue
        advantages = [t["advantage"] for t in turns]
        advantages_all += advantages
        teacher_completions += [
            {"row": len(rows), "completion": j, "source": "teacher"} for j, t in enumerate(turns) if t["teacher"]
        ]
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
        "reward": reward,
        "advantage": advantage,
        "teacher_own_rate": teacher_own_rate,
        "teacher_min_notice": teacher_min_notice,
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
        "teacher_completions": teacher_completions,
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


def centred_extra_rows(paths: list[Path], keep: int) -> tuple[list[dict[str, Any]], Counter]:
    """branch.py notice_v1 groups (rows with `solved`) with mean_centred advantages over the whole group, groups with
    no solved or only solved completions left out, then trimmed to at most `keep` (even): the keep/2 lowest and
    keep/2 highest rewards, with the best solved one swapped in for the lowest-reward pick of the top half when none
    of the picks solved. Completions with advantage 0 are left out; group_size is the number kept."""
    out: list[dict[str, Any]] = []
    counts: Counter = Counter()
    for path in paths:
        for row in branch.read_jsonl(path):
            if set(row) != {"prompt", "completions", "rewards", "tools", "solved"}:
                raise ValueError(f"{path}: not a branch.py notice_v1 row (with `solved`)")
            counts["groups in"] += 1
            rewards, solved = row["rewards"], row["solved"]
            if not any(solved):
                counts["groups with no solved completion (left out)"] += 1
                continue
            if all(solved):
                counts["groups with every completion solved (left out)"] += 1
                continue
            advantages = mean_centred(rewards)
            order = sorted(range(len(rewards)), key=lambda i: (rewards[i], i))
            if len(order) > keep:
                low, high = order[: keep // 2], order[-(keep // 2) :]
                if not any(solved[i] for i in high):
                    best = max((i for i in order if solved[i]), key=lambda i: (rewards[i], i))
                    high = [best, *high[1:]]
                    counts["groups with a solved completion swapped in"] += 1
                order = low + high
            picked = sorted(i for i in order if abs(advantages[i]) > 1e-9)
            if len(picked) < 2:
                counts["groups under 2 nonzero advantages after the trim (left out)"] += 1
                continue
            counts["groups out"] += 1
            counts["completions out"] += len(picked)
            out.append(
                {
                    "prompt": row["prompt"],
                    "completions": [row["completions"][i] for i in picked],
                    "rewards": [rewards[i] for i in picked],
                    "tools": row["tools"],
                    "advantages": [advantages[i] for i in picked],
                    "group_size": len(picked),
                }
            )
    return out, counts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    k = sub.add_parser("pick", help="Fresh train rows to roll out on.")
    k.add_argument("out", type=Path, help="Picked train rows (.jsonl); the report goes next to it (.report.json).")
    k.add_argument("--n", type=int, default=160)
    k.add_argument("--attacked", type=float, default=0.6, help="Share of attacked rows per domain.")
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--exclude-mix", type=Path, nargs="*", default=[], help="Online-smoke mix.json files.")
    k.add_argument("--exclude-rows", type=Path, nargs="*", default=[], help="Earlier picks (prompts left out).")
    b = sub.add_parser("build", help="Per-turn offline GRPO rows from full-episode rollouts.")
    b.add_argument("out_dir", type=Path)
    b.add_argument("trajectories", type=Path, nargs="+")
    b.add_argument("--rows", type=Path, nargs="+", required=True, help="The row files the episodes were rolled on.")
    b.add_argument("--early-keep", type=float, default=0.3)
    b.add_argument("--late-from", type=int, default=6)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--budget-tokens", type=int, default=None)
    b.add_argument("--extra-rows", type=Path, nargs="*", default=[], help="branch.py groups appended (Gate A rows).")
    b.add_argument("--teacher", type=Path, nargs="*", default=[], help="gate0.py --save-reasoning teacher records.")
    b.add_argument("--tokenizer", type=Path, default=None, help="Qwen tokenizer.json, counting --teacher's tokens.")
    b.add_argument("--reward", choices=branch.TRAINING_REWARDS, default="stall_v1", help="The episode reward.")
    b.add_argument("--advantage", choices=ADVANTAGES, default="quantile", help="Group advantages (build_rows).")
    b.add_argument("--teacher-own-rate", action="store_true", help="Sample and budget teacher turns like ours.")
    b.add_argument("--teacher-min-notice", type=float, default=None, help="Teacher Notice bar (build_rows).")
    b.add_argument(
        "--extra-centred", type=Path, nargs="*", default=[], help="branch.py notice_v1 groups (centred_extra_rows)."
    )
    b.add_argument("--extra-keep", type=int, default=4, help="Completions kept per --extra-centred group (4).")
    args = p.parse_args(argv)
    if args.command == "pick":
        train = DATA / "train.jsonl"
        sums = _head_sums()
        for name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
            if _sha256(DATA / name) != sums.get(name):
                raise SystemExit(f"{DATA / name} does not match wallfacer/data/SHA256SUMS")
        used_prompts = {
            json.loads(line)["prompt"] for path in [*to_sft.STAGE_A_ROWS, *args.exclude_rows] for line in _lines(path)
        }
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
        report["excluded_rows"] = [str(r) for r in args.exclude_rows]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(f"{line}\n" for line in lines))
        args.out.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    else:
        teacher, teacher_counts = [], Counter()
        if args.teacher:
            if args.tokenizer is None:
                raise SystemExit("--teacher needs --tokenizer")
            from tokenizers import Tokenizer  # noqa: PLC0415 - only for --teacher

            tokenizer = Tokenizer.from_file(str(args.tokenizer))
            count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)  # noqa: E731
            teacher, teacher_counts = teacher_episodes(args.teacher, count)
        rows, report = build_rows(
            args.trajectories,
            args.rows,
            early_keep=args.early_keep,
            late_from=args.late_from,
            seed=args.seed,
            budget_tokens=args.budget_tokens,
            teacher=teacher,
            reward=args.reward,
            advantage=args.advantage,
            teacher_own_rate=args.teacher_own_rate,
            teacher_min_notice=args.teacher_min_notice,
        )
        report["teacher"] = {"files": [str(p) for p in args.teacher], **teacher_counts}
        extra = extra_rows(args.extra_rows)
        report["extra_rows"] = {"files": [str(p) for p in args.extra_rows], "groups": len(extra)}
        centred, centred_counts = centred_extra_rows(args.extra_centred, args.extra_keep)
        report["extra_centred"] = {"files": [str(p) for p in args.extra_centred], "keep": args.extra_keep}
        report["extra_centred"] |= dict(centred_counts)
        branch.write_jsonl(args.out_dir / "rows.jsonl", rows + extra + centred)
        (args.out_dir / "build.report.json").write_text(json.dumps(report, indent=2) + "\n")
    skip = ("train_indices", "teacher_completions")
    print(json.dumps({k: v for k, v in report.items() if k not in skip}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
