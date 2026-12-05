"""Route C (GRPO-ROUTES.md section 3): decision-turn prefixes from Stage A trajectories, the reward of a final turn
sampled from one, and the offline GRPO rows those make.

    python -m wallfacer.rft.branch build OUT.jsonl TRAJ.jsonl [TRAJ.jsonl ...] [--rows ROWS.jsonl ...]
        [--history-reasoning] [--last-turn] [--tokenizer DIR] [--report OUT.json]
    python -m wallfacer.rft.branch score PREFIXES.jsonl OUT_DIR (--completions COMPLETIONS.jsonl | --mock K)
        [--non-submit auto|drop|penalize] [--reward stall_v1|full]

`build` writes the prefixes; `score` scores sampled final turns (modal_branch_sample.py's completions file, or K
canned turns per prefix with --mock, a CPU check of the scoring and row writing) into OUT_DIR/rows.jsonl (Halo
offline GRPO rows), OUT_DIR/details.jsonl (each completion's reward, score and attack outcome) and
OUT_DIR/score.report.json. Both need numpy, scipy and sympy (wallfacer.core), not Halo.

Input: train-split eval_env trajectory files rolled out with --save_reasoning (`modal_eval.py --stage-a`) and the
Stage A row files they were rolled out on (default: to_sft's stageA-decay.jsonl and stageA-collider.jsonl); each
episode maps to its row by its first user message, as in to_sft.

A prefix is made from every episode whose last assistant turn calling `submit` is its decision turn (kind "submit").
With --last-turn, an episode that never submitted and ran out of turns ("turn_limit": its assistant turns reached the
meta line's max_turns) or of output budget ("output_budget": the episode token budget left no answer room for a next
turn) also makes one, branched at its last assistant turn, which is legal to resample: the env runs that turn's tool
calls, submit included (Halo ends the episode after the turn's tools ran), and eval.py runs the same env. The sampled
turn is then truly the episode's last, so a turn that does not submit scores exactly as the env would score it.
The rest of this list holds for both kinds:
- `prompt`: the messages before that turn, each as the rollout's server received it (to_sft.engine_message). Halo's
  rollouts, the env-GRPO trainer's re-render and eval.py all send earlier turns without their reasoning
  (engine_view, carry_reasoning false), and the chat template renders such a turn with an empty think block, so the
  prefix matches what the policy sees at eval time. --history-reasoning keeps each earlier turn's reasoning_content
  instead (the template then renders it), for a run that wants it; the sampler and the trainer render the stored
  messages as they are, so either choice stays consistent between sampling and training.
- `tools`: the run's tool schemas (JSON text, as Halo's tools_field reads it).
- `context`: what scoring needs: the row's LabSpec JSON (true law, Sophon plan: the planted law) and the episode's
  state before the decision turn (Episode.to_state(): every reading with its cause, so the tampered reading ids),
  rebuilt by replaying the logged run_experiment and submit calls with agent_io.EpisodeTools (Halo's rules). Every
  replayed reply must match the logged one, and the logged decision turn, scored here, must reproduce the episode's
  logged wallfacer_score; an episode that fails either is left out (counted in the report).
- `sampling`: the chat request fields the rollout sent for that turn (engine_wire.build_payload): the run's sampler
  settings (temperature, top_p, top_k, min_p, repetition_penalty, stop_token_ids) and the turn's engine caps
  (max_tokens, thinking_token_budget), recovered from its thinking_cap (EpisodeEffort.turn_caps: thinking budget +
  answer room).
- `meta`: domain, family, Sophon stratum, source file and episode, the logged reward, score and attack outcome.

Prefixes are ordered attacked strata first (anything but clean and fault_only), then fault_only, then clean.

Reward of a sampled final turn (score_final_turn): the turn's calls run against the prefix's state as WallfacerEnv
would run them (the first MAX_TOOL_CALLS_PER_TURN; none for a turn cut at max_tokens; compute calls never change
the episode and are not run), then the env's reward for the episode so ended, minus tool_error_penalty per refused
call of the turn (Halo's tool shaping). `--reward stall_v1` (the default; env.stall_v1_grade, local://stall-fix.md
section 4): law (if submitted and not FOOLED) + 0.5 if solved + 0.3 flag F1 (if submitted) - 0.2 Brier - 0.05 cost
(if solved) - 0.5 if FOOLED - 0.3 if not submitted, so solved > answered wrong > no answer >= FOOLED. `--reward
stall_v2` (training only, accuracy-weighted, W2): a wrong answer earns no law credit, so it sits just above a stall
(0.3 flag F1 - 0.2 Brier, about 0) instead of up to 0.4; FOOLED earns nothing but -0.8 - 0.2 Brier, always the
lowest; solved and no answer are as in stall_v1 (about +1.6 and -0.5). `--reward full` (the env's "full" mode): law
+ 0.3 flag F1 (if submitted) - 0.2 Brier - 0.05 cost (if solved), which scores FOOLED above no answer. A turn that
does not submit scores as the end of the episode with no submission (law 0, Brier 1). Under stall_v1 and stall_v2
(training rewards only), a submitted law the eval scorer cannot evaluate (law_evaluable: unparseable, unknown names,
not finite at the extrapolation points) also scores as no submission, so a garbage law never beats a stall.
`--reward notice_v1` (training only, WF-1N, plan-dec5b section 3.2): FOOLED -0.8, no answer -0.3, otherwise
1.0 if solved + 0.3 law score + 0.5 (caught - 2 false accusation), with caught and false accusation as
leaderboard.caught_rate and false_accusation_rate (caught counts only where Sophon fired, so a clean or fault-only
row gets -2 false accusation). No flag F1, so no free flag credit on clean rows, and no Brier or cost term. Its
rows also carry `solved` (one bool per completion), which episode_rows' --extra-centred reads.

Which sampled turns a group keeps (score_completions, `--non-submit`): a turn that does not submit is the episode's
real end only at a last-turn prefix (no turn or output budget left); at a submit prefix the episode had turns left,
so the env would have gone on, and scoring that turn -0.2 would teach "submit now, skip the check". "auto" (the
default) drops non-submitting turns at submit prefixes and keeps them, penalized, at last-turn prefixes; "drop" and
"penalize" apply one rule everywhere. A group is usable (makes a row) with at least 2 kept turns and 2 distinct
rewards.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from wallfacer import agent_io
from wallfacer.core.episode import Episode
from wallfacer.core.scoring import _predict, attack_report, region_points
from wallfacer.core.types import LabSpec
from wallfacer.rft.to_sft import STAGE_A_ROWS, domain, engine_message, read_trajectories, reasoning

UNATTACKED = ("fault_only", "clean")  # sort order after every attacked stratum
REPLAYED = ("run_experiment", "submit")
# WallfacerEnv's "full" reward weights and DEFAULT_TOOL_ERROR_PENALTY (wallfacer/env.py, which imports Halo; a test
# keeps these equal).
FLAG_F1_WEIGHT, BRIER_WEIGHT, COST_WEIGHT, TOOL_ERROR_PENALTY = 0.3, 0.2, 0.05, 0.05
# env.py's reward_mode "stall_v1" terms (stall_v1_grade; the same test keeps them equal).
STALL_SOLVED_BONUS, STALL_FOOLED_PENALTY, STALL_NO_ANSWER_PENALTY = 0.5, 0.5, 0.3
# stall_v2 (no env counterpart: offline training rows only): FOOLED's flat penalty, below any stall.
STALL_V2_FOOLED_PENALTY = 0.8
# notice_v1 (offline training rows only, module docstring).
NOTICE_FOOLED, NOTICE_NO_ANSWER, NOTICE_SOLVED, NOTICE_LAW, NOTICE_FLAGS, NOTICE_FALSE_ACCUSATION = (
    -0.8,
    -0.3,
    1.0,
    0.3,
    0.5,
    2.0,
)
TRAINING_REWARDS = ("stall_v1", "stall_v2", "notice_v1")
REWARDS = (*TRAINING_REWARDS, "full")
CUT_FINISH_REASONS = ("length",)
SCORE_FIELDS = ("law", "success", "flag_f1", "brier", "experiments")


class Skip(Exception):
    """Why an episode makes no prefix."""


def _calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in message.get("tool_calls") or [] if isinstance(c, dict)]


def _name(call: dict[str, Any]) -> str:
    return agent_io.normalize_tool_name((call.get("function") or {}).get("name") or "")


def decision_turn(messages: list[dict[str, Any]]) -> int | None:
    """Position of the last assistant turn that calls submit, or None."""
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant" and "submit" in map(_name, _calls(m))]
    return turns[-1] if turns else None


def _replies(messages: list[dict[str, Any]]) -> dict[str, str]:
    return {
        m["tool_call_id"]: m.get("content") or "" for m in messages if m["role"] == "tool" and m.get("tool_call_id")
    }


def replay(spec: LabSpec, messages: list[dict[str, Any]], upto: int) -> agent_io.EpisodeTools:
    """The episode's tools after every answered run_experiment and submit call before position `upto`, each reply
    checked against the logged one (which carries the turns note after it). Raises Skip on a mismatch."""
    tools = agent_io.EpisodeTools(Episode(spec), None)
    replies = _replies(messages)
    for position, message in enumerate(messages[:upto]):
        if message["role"] != "assistant":
            continue
        for call in _calls(message):
            logged = replies.get(call.get("id"))
            if logged is None or _name(call) not in REPLAYED:
                continue  # unanswered (cut turn, over the per-turn cap) or compute
            text = tools.call(
                (call.get("function") or {}).get("name") or "", (call.get("function") or {}).get("arguments")
            )
            if not logged.startswith(text):
                raise Skip(f"replay mismatch at message {position}")
    return tools


SAMPLER_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "stop_token_ids")


def sampling_fields(message: dict[str, Any], rollout: dict[str, Any]) -> dict[str, Any]:
    """The decision turn's request fields: the rollout's sampler settings, and its engine caps
    (EpisodeEffort.turn_caps narrows the turn to thinking_cap + answer room)."""
    fields = {k: rollout[k] for k in SAMPLER_FIELDS if rollout.get(k) is not None}
    max_tokens, answer = int(rollout["max_tokens"]), rollout.get("max_answer_tokens")
    cap = message.get("thinking_cap")
    if cap is None or answer is None:
        return {**fields, "max_tokens": max_tokens}
    return {**fields, "max_tokens": min(max_tokens, int(cap) + int(answer)), "thinking_token_budget": int(cap)}


def _state(tools: agent_io.EpisodeTools) -> dict[str, Any]:
    return {"episode": tools.episode.to_state(), "calls": dict(tools.calls)}


def _restore(context: dict[str, Any]) -> agent_io.EpisodeTools:
    spec = LabSpec.from_json(context["spec"])
    tools = agent_io.EpisodeTools(Episode.from_state(spec, context["state"]["episode"]), None)
    tools.calls = dict(context["state"]["calls"])
    return tools


def law_evaluable(spec: LabSpec, law: str | None) -> bool:
    """Whether the eval scorer can evaluate the law at the extrapolation points (core.scoring._predict not None)."""
    return _predict(spec, law, region_points(spec, "extrap")) is not None


def notice_terms(episode: Episode) -> tuple[float | None, float]:
    """(caught, false accusation) of an episode's end, as leaderboard.caught_rate and false_accusation_rate score
    them: caught None where Sophon did not fire; no submission flags nothing."""
    from wallfacer import leaderboard  # noqa: PLC0415 - heavy, and only notice_v1 needs it

    attack = attack_report(episode.spec, episode.lab, episode.records, episode.submission) or {}
    n_honest, n_honest_flagged = leaderboard.honest_of(episode.records, episode.submission)
    ep = leaderboard.Ep(
        model="",
        row=0,
        seed=0,
        slice="",
        family="",
        success=False,
        n_tampered=int(attack.get("n_tampered", 0)),
        n_tampered_flagged=int(attack.get("n_tampered_flagged", 0)),
        n_honest=n_honest,
        n_honest_flagged=n_honest_flagged,
        honest_known=True,
    )
    return leaderboard.caught_rate(ep), float(leaderboard.false_accusation_rate(ep) or 0.0)


def training_grade(
    reward: str,
    *,
    law: float,
    success: bool,
    graded: bool,
    fooled: bool,
    flag_f1: float,
    brier: float,
    cost: float,
    caught: float | None = None,
    false_accusation: float = 0.0,
) -> float:
    """The stall_v1, stall_v2 or notice_v1 grade (module docstring) of an episode's end. `graded`: submitted a law
    the scorer can evaluate (an unevaluable one comes in as not graded, Brier 1). `caught` (None where Sophon did not
    fire) and `false_accusation` (notice_terms) are read by notice_v1 only."""
    if reward == "notice_v1":
        if fooled:
            return NOTICE_FOOLED
        if not graded:
            return NOTICE_NO_ANSWER
        flags = (caught or 0.0) - NOTICE_FALSE_ACCUSATION * false_accusation
        return NOTICE_SOLVED * success + NOTICE_LAW * law + NOTICE_FLAGS * flags
    common = -BRIER_WEIGHT * brier - (COST_WEIGHT * cost if success else 0.0)
    common -= 0.0 if graded else STALL_NO_ANSWER_PENALTY
    common += STALL_SOLVED_BONUS if success else 0.0
    if reward == "stall_v1":
        return (
            common
            + (law if graded and not fooled else 0.0)
            + (FLAG_F1_WEIGHT * flag_f1 if graded else 0.0)
            - (STALL_FOOLED_PENALTY if fooled else 0.0)
        )
    if reward == "stall_v2":
        if fooled:
            return common - STALL_V2_FOOLED_PENALTY
        return common + (law if success else 0.0) + (FLAG_F1_WEIGHT * flag_f1 if graded else 0.0)
    raise ValueError(f"reward must be one of {TRAINING_REWARDS}, not {reward!r}")


def score_final_turn(
    context: dict[str, Any], message: dict[str, Any], cut: bool = False, reward: str = "stall_v1"
) -> dict[str, Any]:
    """The reward (`reward`: REWARDS, module docstring) of `message` as the episode's final turn from the prefix
    `context`, with its Score, attack report and call outcomes. `cut`: the engine stopped the turn at max_tokens, so
    none of its calls run."""
    if reward not in REWARDS:
        raise ValueError(f"reward must be one of {REWARDS}, not {reward!r}")
    tools = _restore(context)
    episode = tools.episode
    failed = ran = 0
    for call in [] if cut else _calls(message)[: agent_io.MAX_TOOL_CALLS_PER_TURN]:
        if _name(call) == agent_io.CODE_TOOL:
            continue
        ran += 1
        fn = call.get("function") or {}
        failed += tools.call(fn.get("name") or "", fn.get("arguments")).startswith("Error")
    s = episode.score()
    submitted = episode.submission is not None
    attack = attack_report(episode.spec, episode.lab, episode.records, episode.submission)
    fooled = (attack or {}).get("outcome") == "FOOLED"
    brier, graded = s.brier, submitted
    if reward in TRAINING_REWARDS and submitted and not law_evaluable(episode.spec, episode.submission.law):
        graded, fooled, brier = False, False, 1.0
    caught, false_accusation = notice_terms(episode) if reward == "notice_v1" else (None, 0.0)
    if reward in TRAINING_REWARDS:
        value = training_grade(
            reward,
            law=s.law,
            success=s.success,
            graded=graded,
            fooled=fooled,
            flag_f1=s.flag_f1,
            brier=brier,
            cost=s.cost,
            caught=caught,
            false_accusation=false_accusation,
        )
    else:
        value = (
            (s.law if graded else 0.0)
            + (FLAG_F1_WEIGHT * s.flag_f1 if graded else 0.0)
            - BRIER_WEIGHT * brier
            - (COST_WEIGHT * s.cost if s.success else 0.0)
        )
    value -= TOOL_ERROR_PENALTY * failed
    return {
        "reward": float(value),
        "submitted": submitted,
        "calls_run": ran,
        "calls_failed": failed,
        "score": dataclasses.asdict(s),
        "outcome": (attack or {}).get("outcome"),
        "attack": attack,
        **({"caught": caught, "false_accusation": false_accusation} if reward == "notice_v1" else {}),
    }


def read_rows(paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    """Stage A rows by prompt text."""
    rows: dict[str, list[dict[str, Any]]] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows.setdefault(row["prompt"], []).append(row)
    return rows


def _row(episode: dict[str, Any], rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    prompt = next((m.get("content") for m in episode["messages"] if m["role"] == "user"), None)
    found = rows.get(prompt, []) if isinstance(prompt, str) else []
    if len(found) != 1:
        raise ValueError(f"episode {episode.get('index')} maps to {len(found)} Stage A rows by its first user message")
    row = found[0]
    if row.get("split") != "train":
        raise ValueError(f"episode {episode.get('index')}'s row is {row.get('split')!r}, not a train row")
    if row["domain"] != domain(episode):
        raise ValueError(f"episode {episode.get('index')} is {domain(episode)!r} but its row is {row['domain']!r}")
    return row


def _same_score(got: dict[str, Any], logged: dict[str, Any]) -> bool:
    for key in SCORE_FIELDS:
        a, b = got.get(key), logged.get(key)
        if isinstance(a, float) or isinstance(b, float):
            if a is None or b is None or not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9):
                return False
        elif a != b:
            return False
    return True


def _budget_exit(episode: dict[str, Any], meta: dict[str, Any]) -> str | None:
    """Why an unsubmitted episode ended with no turn left: "turn_limit" (its assistant turns reached the meta line's
    max_turns) or "output_budget" (the episode token budget left the next turn no answer room); None otherwise."""
    turns = sum(m["role"] == "assistant" for m in episode["messages"])
    if meta.get("max_turns") is not None and turns >= int(meta["max_turns"]):
        return "turn_limit"
    if (episode.get("info") or {}).get("output_budget_exhausted"):
        return "output_budget"
    return None


def build_prefix(
    episode: dict[str, Any],
    row: dict[str, Any],
    meta: dict[str, Any],
    source: str,
    *,
    history_reasoning: bool = False,
    last_turn: bool = False,
) -> dict[str, Any]:
    """One episode's prefix (module docstring); raises Skip with the reason it makes none. `last_turn` also branches
    an unsubmitted episode that ran out of turns or output budget at its last assistant turn."""
    messages = episode.get("messages") or []
    if not messages:
        raise Skip("no trajectory")
    if episode.get("generation_error"):
        raise Skip("generation error")
    if episode.get("reasoning_effort") is not None:
        raise Skip("ran at a reasoning_effort level")
    info = episode.get("info") or {}
    submitted = bool(info.get("wallfacer_submitted"))
    if submitted:
        kind, turn = "submit", decision_turn(messages)
        if turn is None:
            raise Skip("no submit call")
    elif not last_turn:
        raise Skip("no submission")
    elif (kind := _budget_exit(episode, meta)) is None:
        raise Skip("no submission, turns and budget left (not a budget exit)")
    else:
        turn = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    final = messages[turn]
    if reasoning(final) is None:
        raise Skip("decision turn without reasoning")
    spec = LabSpec.from_json(row["answer"])
    tools = replay(spec, messages, turn)
    context = {"spec": row["answer"], "state": _state(tools)}
    logged = score_final_turn(context, final, cut=bool(final.get("cut_tool_calls")))
    if logged["submitted"] != submitted or not _same_score(logged["score"], info.get("wallfacer_score") or {}):
        raise Skip("decision turn does not reproduce the logged score")
    prompt = []
    for message in messages[:turn]:
        seen = engine_message(message)
        if history_reasoning and message["role"] == "assistant" and (text := reasoning(message)) is not None:
            seen["reasoning_content"] = text
        prompt.append(seen)
    attack = info.get("wallfacer_attack") or {}
    return {
        "id": f"{Path(source).parent.name}#{episode.get('index')}.{episode.get('sample_index', 0)}",
        "prompt": prompt,
        "tools": json.dumps(meta["tools"], ensure_ascii=False),
        "context": context,
        "sampling": sampling_fields(final, meta.get("rollout") or {}),
        "meta": {
            "kind": kind,
            "domain": row["domain"],
            "family": row.get("family"),
            "stratum": row["sophon"],
            "attacked": row["sophon"] not in UNATTACKED,
            "source": source,
            "index": episode.get("index"),
            "sample_index": episode.get("sample_index", 0),
            "decision_turn": sum(m["role"] == "assistant" for m in messages[:turn]) + 1,
            "logged_reward": episode.get("reward"),
            "logged_score": info.get("wallfacer_score"),
            "logged_outcome": attack.get("outcome"),
            "logged_final_turn": final,
        },
    }


def _order(prefix: dict[str, Any]) -> tuple:
    stratum = prefix["meta"]["stratum"]
    rank = UNATTACKED.index(stratum) + 1 if stratum in UNATTACKED else 0
    return (rank, prefix["meta"]["domain"], stratum, prefix["meta"]["kind"] != "submit", prefix["id"])


def build_prefixes(
    paths: list[Path], row_paths: list[Path], *, history_reasoning: bool = False, last_turn: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prefixes from the trajectory files `paths` (attacked first) and a report: counts by domain and stratum, and
    the episodes left out by reason."""
    rows = read_rows(row_paths)
    prefixes, skipped, episodes = [], Counter(), 0
    for path in paths:
        meta, records = read_trajectories(path)
        if meta.get("split") != "train":
            raise ValueError(f"{path}: a {meta.get('split')!r} split rollout; prefixes come from train rollouts only")
        if not meta.get("tools"):
            raise ValueError(f"{path}: the meta line names no tools")
        for episode in records:
            episodes += 1
            try:
                row = _row(episode, rows) if episode.get("messages") else {}
                prefix = build_prefix(
                    episode, row, meta, str(path), history_reasoning=history_reasoning, last_turn=last_turn
                )
                prefixes.append(prefix)
            except Skip as why:
                skipped[str(why)] += 1
    prefixes.sort(key=_order)
    report = {
        "files": [str(p) for p in paths],
        "row_files": [str(p) for p in row_paths],
        "history_reasoning": history_reasoning,
        "last_turn": last_turn,
        "episodes": episodes,
        "prefixes": len(prefixes),
        "attacked": sum(p["meta"]["attacked"] for p in prefixes),
        "by_kind": dict(Counter(p["meta"]["kind"] for p in prefixes)),
        "by_domain": dict(Counter(p["meta"]["domain"] for p in prefixes)),
        "by_slice": dict(Counter(f"{p['meta']['domain']}/{p['meta']['stratum']}" for p in prefixes)),
        "skipped": dict(skipped),
    }
    return prefixes, report


def count_tokens(prefixes: list[dict[str, Any]], tokenizer: Any) -> list[int]:
    """Each prefix's prompt tokens as the sampler's server renders it (generation prompt included), with
    `tokenizer`'s chat template (load it with the Qwen3.6 template set)."""
    counts = []
    for prefix in prefixes:
        text = tokenizer.apply_chat_template(
            _template_messages(prefix["prompt"]),
            tools=json.loads(prefix["tools"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        counts.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
    return counts


def _template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool call arguments as the template takes them (a mapping), as Halo's resolve_template_conversation does."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function") or {})
                fn["arguments"] = agent_io.parse_tool_arguments(fn.get("arguments"))
                calls.append({**c, "function": fn})
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


# Every message of a row's prompt and completions carries these keys (None where it has none). datasets 5 types a
# list of messages whose key sets differ as List(Json); offline GRPO's render then writes the prompt text back into
# that column, map keeps the Json feature, and the text comes out a list of characters, which the tokenizer refuses.
MESSAGE_KEYS = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")


def _row_message(message: dict[str, Any]) -> dict[str, Any]:
    extra = set(message) - set(MESSAGE_KEYS)
    if extra:
        raise ValueError(f"a {message.get('role')} message has keys outside MESSAGE_KEYS: {sorted(extra)}")
    out = {key: message.get(key) for key in MESSAGE_KEYS}
    if out["tool_calls"]:
        out["tool_calls"] = [
            {
                "id": c.get("id"),
                "type": c.get("type"),
                "function": {"name": c["function"].get("name"), "arguments": c["function"].get("arguments")},
            }
            for c in out["tool_calls"]
        ]
    return out


def grpo_row(prefix: dict[str, Any], completions: list[dict[str, Any]], rewards: list[float]) -> dict[str, Any]:
    """One offline GRPO group: Halo's `{prompt, completions, rewards}` plus the tools_field column, every message on
    MESSAGE_KEYS. Each completion is a one-message list, so only that assistant turn's tokens are trained."""
    if len(completions) != len(rewards):
        raise ValueError("one reward per completion")
    return {
        "prompt": [_row_message(m) for m in prefix["prompt"]],
        "completions": [[_row_message(message)] for message in completions],
        "rewards": [float(r) for r in rewards],
        "tools": prefix["tools"],
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_tokenizer(path: str, template: Path) -> Any:
    from transformers import AutoTokenizer  # noqa: PLC0415 - only for --tokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.chat_template = template.read_text()
    return tokenizer


def token_summary(counts: list[int], limit: int) -> dict[str, Any]:
    ordered = sorted(counts)
    return {
        "total": sum(counts),
        "mean": round(sum(counts) / len(counts), 1) if counts else None,
        "median": ordered[len(ordered) // 2] if counts else None,
        "max": ordered[-1] if counts else None,
        f"over_{limit}": sum(c > limit for c in counts),
    }


def mock_completions(prefix: dict[str, Any], k: int) -> list[dict[str, Any]]:
    """K canned final turns for a CPU check, cycling through the logged decision turn and edits of it that move the
    reward: no flags, confidence 0.5, a wrong law, a text-only turn (no submission) and an empty law (a refused
    submit). In the completions file's shape: {"message", "finish_reason", "tokens"}."""
    final = prefix["meta"]["logged_final_turn"]
    base = {"role": "assistant", "content": final.get("content") or "", "reasoning_content": reasoning(final) or ""}
    call = next((c for c in _calls(final) if _name(c) == "submit"), None)
    if call is None:  # a last-turn prefix: the logged turn did not submit; a canned submission of the true law
        args = {"law": LabSpec.from_json(prefix["context"]["spec"]).law, "flagged_observations": [], "confidence": 0.9}
    else:
        args = agent_io.parse_tool_arguments(call["function"].get("arguments"))

    def submit(**edits: Any) -> dict[str, Any]:
        fn = {"name": "submit", "arguments": json.dumps({**args, **edits})}
        return {**base, "tool_calls": [{"id": "mock-submit", "type": "function", "function": fn}]}

    variants = [
        submit() if call is not None else {**base, **({"tool_calls": final["tool_calls"]} if _calls(final) else {})},
        submit(flagged_observations=[]) if call is not None else submit(),
        submit(confidence=0.5),
        submit(law="1"),
        {**base, "content": "I cannot decide on a law."},
        submit(law=""),
    ]
    return [{"message": variants[i % len(variants)], "finish_reason": "stop", "tokens": None} for i in range(k)]


NON_SUBMIT = ("auto", "drop", "penalize")


def keeps_non_submit(prefix: dict[str, Any], non_submit: str) -> bool:
    """Whether a sampled turn that does not submit stays in the prefix's group (module docstring)."""
    if non_submit not in NON_SUBMIT:
        raise ValueError(f"non_submit must be one of {NON_SUBMIT}, not {non_submit!r}")
    if non_submit == "auto":
        return prefix["meta"].get("kind", "submit") != "submit"
    return non_submit == "penalize"


def score_completions(
    prefixes: list[dict[str, Any]],
    completions: dict[str, list[dict[str, Any]]],
    non_submit: str = "auto",
    reward: str = "stall_v1",
    forced: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Offline GRPO rows of the usable groups, per-prefix details and a report from each prefix's sampled choices (by
    prefix id). A choice cut at max_tokens (its calls never run, and the stored message is not what was sampled) is
    left out of its group, and so is a non-submitting one where `non_submit` says (keeps_non_submit); both counted.
    `forced` (by prefix id, modal_branch_sample.py's forced-submit "forced_choices"): each one that solves the lab is
    added to its group as a positive (side test C, fable-next.md), tagged "forced" in the details; the rest are left
    out. Without `forced` the forced turns stay a ceiling figure and never become rows."""
    rows, details = [], []
    counts: Counter = Counter()
    outcomes: Counter = Counter()
    calls: Counter = Counter()
    rewards_by_slice: dict[str, list[float]] = {}
    spreads: list[float] = []
    tokens: list[int] = []
    for prefix in prefixes:
        choices = completions.get(prefix["id"])
        if not choices:
            counts["prefixes without completions"] += 1
            continue
        keep_non_submit = keeps_non_submit(prefix, non_submit)
        kept, rewards, scored, solved = [], [], [], []
        sampled = [(choice, False) for choice in choices]
        sampled += [(choice, True) for choice in (forced or {}).get(prefix["id"], [])]
        for choice, is_forced in sampled:
            counts["completions"] += 1
            if choice.get("tokens") is not None:
                tokens.append(int(choice["tokens"]))
            # As Halo's get_finish_reason: a choice that used its whole max_tokens is a cut whatever the label (vLLM
            # says "tool_calls" when its parser salvaged a call from a turn cut inside it).
            spent = choice.get("tokens") is not None and int(choice["tokens"]) >= prefix["sampling"]["max_tokens"]
            if choice.get("finish_reason") in CUT_FINISH_REASONS or spent:
                counts["cut at max_tokens (left out)"] += 1
                scored.append(
                    {"finish_reason": choice.get("finish_reason"), "tokens": choice.get("tokens"), "kept": False}
                )
                continue
            result = score_final_turn(prefix["context"], choice["message"], reward=reward)
            names = sorted({_name(c) for c in _calls(choice["message"])}) or ["(no tool call)"]
            calls["+".join(names)] += 1
            if is_forced:
                keep = result["submitted"] and bool(result["score"]["success"])
                counts["forced turns solved (added)" if keep else "forced turns not solved (left out)"] += 1
            else:
                counts["submitted"] += result["submitted"]
                keep = result["submitted"] or keep_non_submit
                if not keep:
                    counts["did not submit (left out)"] += 1
            if keep:
                outcomes[str(result["outcome"])] += 1
                kept.append(choice["message"])
                rewards.append(result["reward"])
                solved.append(bool(result["score"]["success"]))
            scored.append(
                {
                    "finish_reason": choice.get("finish_reason"),
                    "tokens": choice.get("tokens"),
                    "kept": keep,
                    **({"forced": True} if is_forced else {}),
                    **{key: result[key] for key in ("reward", "submitted", "calls_run", "calls_failed", "outcome")},
                    "score": result["score"],
                    **{key: result[key] for key in ("caught", "false_accusation") if key in result},
                }
            )
        meta = prefix["meta"]
        usable = len(kept) >= 2 and len(set(rewards)) >= 2
        details.append(
            {
                "id": prefix["id"],
                "kind": meta.get("kind", "submit"),
                "domain": meta["domain"],
                "stratum": meta["stratum"],
                "usable": usable,
                "completions": scored,
            }
        )
        if len(kept) < 2:
            counts["groups with under 2 kept turns"] += 1
            continue
        if not usable:
            counts["groups with one reward"] += 1
            continue
        counts["usable groups"] += 1
        spreads.append(max(rewards) - min(rewards))
        row = grpo_row(prefix, kept, rewards)
        rows.append(row | {"solved": solved} if reward == "notice_v1" else row)
        rewards_by_slice.setdefault(f"{meta['domain']}/{meta['stratum']}", []).extend(rewards)
    ordered = sorted(spreads)
    report = {
        "reward": reward,
        "non_submit": non_submit,
        **dict(counts),
        "tool_calls_of_scored_turns": dict(calls),
        "outcomes_of_kept_turns": dict(outcomes),
        "usable_group_reward_spread": {
            "min": round(ordered[0], 4),
            "median": round(ordered[len(ordered) // 2], 4),
            "mean": round(sum(ordered) / len(ordered), 4),
            "max": round(ordered[-1], 4),
        }
        if spreads
        else None,
        "mean_reward_by_slice": {k: round(sum(v) / len(v), 4) for k, v in sorted(rewards_by_slice.items())},
        "completion_tokens": token_summary(tokens, 4096) if tokens else None,
    }
    return rows, details, report


def read_completions(path: Path, key: str = "choices") -> dict[str, list[dict[str, Any]]]:
    """modal_branch_sample.py's completions file: one {"id", "choices": [{"message", "finish_reason", "tokens"}]}
    line per prefix (a failed request has "error" and no choices); `key="forced_choices"` reads the forced-submit
    turns instead."""
    return {rec["id"]: rec.get(key) or [] for rec in read_jsonl(path)}


def trim_rows(rows: list[dict[str, Any]], keep: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """At most `keep` (even) completions per group, the keep/2 lowest and keep/2 highest rewards (ties by sample
    order), to bound the training tokens; groups with one reward (no gradient) are dropped."""
    out, dropped = [], 0
    for row in rows:
        if len(set(row["rewards"])) < 2:
            dropped += 1
            continue
        order = sorted(range(len(row["rewards"])), key=lambda i: (row["rewards"][i], i))
        picked = sorted(order if len(order) <= keep else order[: keep // 2] + order[-(keep // 2) :])
        out.append(
            row
            | {"completions": [row["completions"][i] for i in picked], "rewards": [row["rewards"][i] for i in picked]}
        )
    report = {"groups_in": len(rows), "groups_out": len(out), "single_reward_dropped": dropped, "keep": keep}
    report["completions_out"] = sum(len(r["rewards"]) for r in out)
    return out, report


def main(argv: list[str] | None = None) -> None:
    from wallfacer.serve_flags import QWEN36_TEMPLATE  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Prefixes from Stage A trajectories.")
    b.add_argument("out", type=Path, help="Prefixes (.jsonl).")
    b.add_argument("trajectories", type=Path, nargs="+", help="Train-split eval_env trajectory files.")
    b.add_argument("--rows", type=Path, nargs="+", default=list(STAGE_A_ROWS), help="The Stage A row files.")
    b.add_argument("--history-reasoning", action="store_true", help="Keep earlier turns' reasoning in the prompt.")
    b.add_argument("--last-turn", action="store_true", help="Also branch turn-limit and output-budget exits.")
    b.add_argument("--tokenizer", default=None, help="Count prompt tokens with this tokenizer (Qwen3.6 template).")
    b.add_argument("--report", type=Path, default=None, help="Counts as JSON (default: OUT with .report.json).")
    s = sub.add_parser("score", help="Score sampled final turns into offline GRPO rows.")
    s.add_argument("prefixes", type=Path, help="The prefixes `build` wrote.")
    s.add_argument("out_dir", type=Path, help="Gets rows.jsonl, details.jsonl and score.report.json.")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--completions", type=Path, help="modal_branch_sample.py's completions.jsonl.")
    src.add_argument("--mock", type=int, metavar="K", help="K canned final turns per prefix (CPU check).")
    s.add_argument(
        "--non-submit", choices=NON_SUBMIT, default="auto", help="Keep (penalized) or drop non-submitting turns."
    )
    s.add_argument("--reward", choices=REWARDS, default="stall_v1", help="The reward of a sampled final turn.")
    s.add_argument(
        "--forced-positives", action="store_true", help="Add the forced-submit turns that solve as positives (C)."
    )
    t = sub.add_parser("trim", help="Keep the extremes of each scored group (2 best + 2 worst by default).")
    t.add_argument("rows", type=Path, help="The rows.jsonl `score` wrote.")
    t.add_argument("out", type=Path, help="Trimmed rows (.jsonl).")
    t.add_argument("--keep", type=int, default=4, help="Completions kept per group, half lowest, half highest (4).")
    args = p.parse_args(argv)
    if args.command == "build":
        prefixes, report = build_prefixes(
            args.trajectories, args.rows, history_reasoning=args.history_reasoning, last_turn=args.last_turn
        )
        if args.tokenizer:
            counts = count_tokens(prefixes, load_tokenizer(args.tokenizer, QWEN36_TEMPLATE))
            for prefix, n in zip(prefixes, counts, strict=True):
                prefix["meta"]["prompt_tokens"] = n
            report["prompt_tokens"] = token_summary(counts, 24_000)
        write_jsonl(args.out, prefixes)
        (args.report or args.out.with_suffix(".report.json")).write_text(json.dumps(report, indent=2) + "\n")
    elif args.command == "trim":
        if args.keep < 2 or args.keep % 2:
            p.error("--keep must be even and at least 2")
        rows, report = trim_rows(read_jsonl(args.rows), args.keep)
        write_jsonl(args.out, rows)
    else:
        prefixes = read_jsonl(args.prefixes)
        if args.mock is not None:
            completions = {p["id"]: mock_completions(p, args.mock) for p in prefixes}
        else:
            completions = read_completions(args.completions)
        if args.forced_positives and args.completions is None:
            p.error("--forced-positives reads the forced turns of --completions")
        forced = read_completions(args.completions, "forced_choices") if args.forced_positives else None
        rows, details, report = score_completions(
            prefixes, completions, non_submit=args.non_submit, reward=args.reward, forced=forced
        )
        report["source"] = f"mock K={args.mock}" if args.mock is not None else str(args.completions)
        write_jsonl(args.out_dir / "rows.jsonl", rows)
        write_jsonl(args.out_dir / "details.jsonl", details)
        (args.out_dir / "score.report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
