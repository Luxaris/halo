"""RFT Stage B data (ENDGAME-PLAN.md 8.6): kept Stage A episodes as Halo SFT tool-use rows.

    python -m wallfacer.rft.to_sft OUT.jsonl TRAJ.jsonl [TRAJ.jsonl ...] [--report OUT.report.json]

Input: eval_env trajectory files, `pass<i>.trajectories.jsonl` from `modal_eval.py --stage-a`, which runs eval.py with
--save_reasoning so every assistant turn keeps its reasoning as `reasoning_content`. Line 1 of a file is the run's
meta (the tool schemas among it), every other line an episode.

Filter, on the scores the episode records carry (`info.wallfacer_score`, `info.wallfacer_attack`, `info.slices`):
- every domain: the episode succeeded (wallfacer_score.success), has no generation error and was not
  `confidently_fooled`;
- decay: flag F1 at least 0.5, at most 1 kept episode per row and at most 12 clean episodes;
- collider: no F1 floor, at most 3 kept episodes per row.
Where a cap binds, the episodes with the highest reward stay (ties: the earlier file, row and sample).

Rows: one per assistant turn of a kept episode, in Halo's SFT shape. `prompt` is the conversation up to and including
that turn, `tools` the run's tool schemas, both stored as JSON text (Halo parses either column), so Arrow never
merges the messages' or the schemas' keys into nulls the template would render. Every earlier assistant turn is
exactly what the server was sent at rollout time (Halo's engine view without carry_reasoning: no reasoning, no
trajectory-only fields), and the last one carries its own reasoning. With `train_on_last_assistant_only` the loss
falls on that turn alone, so each turn trains on the context it was sampled in. A turn cut at the token cap (it has
`cut_tool_calls`), empty (no text, no call) or without reasoning makes no row; it stays in the later rows' history
as the model saw it. A turn without reasoning would train an empty think block, which also merges with the
generation prompt's last token, so its row would not hold the rollout's prompt.

A file whose kept episodes carry no reasoning at all is refused (it was rolled out without --save_reasoning);
--allow-missing-reasoning converts it anyway, every turn without its reasoning, for format checks only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DECAY_MIN_F1 = 0.5
PER_ROW_CAP = {"decay": 1, "collider": 3}
DECAY_CLEAN_CAP = 12
# Message.to_dict's keys: what the rollout's server received for a message.
ENGINE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id")
REASONING_KEYS = ("reasoning_content", "thinking")


def read_trajectories(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The meta line and the episode lines of one eval_env trajectory file."""
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not lines or lines[0].get("type") != "meta":
        raise ValueError(f"{path}: line 1 is not an eval_env meta line")
    return lines[0], [rec for rec in lines[1:] if rec.get("type") == "episode"]


def domain(episode: dict[str, Any]) -> str:
    return (episode.get("info") or {}).get("slices", {}).get("domain") or episode.get("group") or ""


def sophon_slice(episode: dict[str, Any]) -> str:
    return (episode.get("info") or {}).get("slices", {}).get("sophon") or ""


def rejection(episode: dict[str, Any]) -> str | None:
    """Why the 8.6 filter drops this episode before the caps, or None if it passes."""
    info = episode.get("info")
    if not info or not episode.get("messages"):
        return "no trajectory"
    if episode.get("generation_error"):
        return "generation error"
    score = info.get("wallfacer_score") or {}
    if not score.get("success"):
        return "not solved"
    if (info.get("wallfacer_attack") or {}).get("confidently_fooled"):
        return "confidently fooled"
    dom = domain(episode)
    if dom not in PER_ROW_CAP:
        return f"unknown domain {dom!r}"
    if dom == "decay" and (score.get("flag_f1") or 0.0) < DECAY_MIN_F1:
        return "decay flag F1 under 0.5"
    return None


def _rank(item: tuple[tuple[int, int], dict[str, Any]]) -> tuple:
    (source, index), episode = item
    return (-(episode.get("reward") or 0.0), source, index, episode.get("sample_index", 0))


def select(episodes: list[tuple[tuple[int, int], dict[str, Any]]]) -> tuple[list, Counter]:
    """The kept episodes in rank order, and the drop count by reason. `episodes` pairs each episode with its row key
    (file number, row index in that file)."""
    dropped: Counter = Counter()
    passing = []
    for key, episode in episodes:
        reason = rejection(episode)
        if reason is None:
            passing.append((key, episode))
        else:
            dropped[reason] += 1
    per_row: dict[tuple[int, int], int] = defaultdict(int)
    clean = 0
    kept = []
    for key, episode in sorted(passing, key=_rank):
        dom = domain(episode)
        if per_row[key] >= PER_ROW_CAP[dom]:
            dropped[f"{dom} per-row cap"] += 1
            continue
        if dom == "decay" and sophon_slice(episode) == "clean":
            if clean >= DECAY_CLEAN_CAP:
                dropped["decay clean cap"] += 1
                continue
            clean += 1
        per_row[key] += 1
        kept.append((key, episode))
    return kept, dropped


def engine_message(message: dict[str, Any]) -> dict[str, Any]:
    """The message as the rollout's server received it (Message.to_dict: role and content, then name, tool_calls and
    tool_call_id where set)."""
    out = {"role": message["role"], "content": message.get("content")}
    out.update({k: message[k] for k in ENGINE_KEYS[2:] if message.get(k)})
    return out


def reasoning(message: dict[str, Any]) -> str | None:
    """The turn's reasoning, or None when it has none (the template trims whitespace-only reasoning to nothing)."""
    return next((message[k] for k in REASONING_KEYS if (message.get(k) or "").strip()), None)


def trainable_turn(message: dict[str, Any]) -> str | None:
    """Why an assistant turn makes no row, or None if it does."""
    if message.get("cut_tool_calls"):
        return "cut at the token cap"
    if not message.get("tool_calls") and not (message.get("content") or "").strip():
        return "empty"
    return None


def turn_rows(
    episode: dict[str, Any], tools: list[dict[str, Any]], *, require_reasoning: bool = True
) -> tuple[list[dict[str, str]], list[int], Counter]:
    """One SFT row per trainable assistant turn, the position of each row's turn in the episode's messages, and the
    skipped turns by reason. `require_reasoning=False` (format checks only) keeps the turns without reasoning."""
    if episode.get("reasoning_effort") is not None:
        raise ValueError(
            f"episode {episode.get('index')} ran at reasoning_effort {episode['reasoning_effort']!r}; these rows carry "
            "no level, so the render would differ from the rollout's"
        )
    tools_json = json.dumps(tools, ensure_ascii=False)
    history: list[dict[str, Any]] = []
    rows, turns, skipped = [], [], Counter()
    for position, message in enumerate(episode["messages"]):
        seen = engine_message(message)
        if message["role"] == "assistant":
            why = trainable_turn(message)
            if why is None and require_reasoning and reasoning(message) is None:
                why = "no reasoning"
            if why is None:
                last = dict(seen)
                if (text := reasoning(message)) is not None:
                    last["reasoning_content"] = text
                rows.append({"prompt": json.dumps([*history, last], ensure_ascii=False), "tools": tools_json})
                turns.append(position)
            else:
                skipped[why] += 1
        history.append(seen)
    return rows, turns, skipped


def convert(
    paths: list[Path], allow_missing_reasoning: bool = False
) -> tuple[list[dict[str, str]], list[tuple[dict[str, Any], int]], dict[str, Any]]:
    """Rows, each row's source (its episode and the position of its turn there), and a report (counts by domain and
    slice, drops, skipped turns) for the trajectory files `paths`."""
    tools = None
    episodes = []
    for number, path in enumerate(paths):
        meta, records = read_trajectories(path)
        if tools is None:
            tools = meta.get("tools")
        elif meta.get("tools") != tools:
            raise ValueError(f"{path}: its tool schemas differ from {paths[0]}'s")
        episodes += [((number, rec["index"]), rec) for rec in records]
    if not tools:
        raise ValueError("the trajectory meta names no tools")
    kept, dropped = select(episodes)
    has_reasoning = any(reasoning(m) for _, ep in kept for m in ep["messages"] if m["role"] == "assistant")
    if kept and not has_reasoning and not allow_missing_reasoning:
        raise ValueError(
            "no kept assistant turn carries reasoning: roll out with eval.py --save_reasoning (modal_eval.py "
            "--stage-a sets it), or pass --allow-missing-reasoning for a format check that is never trained on"
        )
    rows, sources, skipped = [], [], Counter()
    for _, episode in kept:
        episode_rows, turns, episode_skipped = turn_rows(episode, tools, require_reasoning=has_reasoning)
        rows += episode_rows
        sources += [(episode, position) for position in turns]
        skipped += episode_skipped
    report = {
        "files": [str(p) for p in paths],
        "episodes": len(episodes),
        "kept": len(kept),
        "kept_by_slice": dict(Counter(f"{domain(ep)}/{sophon_slice(ep)}" for _, ep in kept)),
        "dropped": dict(dropped),
        "rows": len(rows),
        "rows_with_reasoning": sum(
            reasoning(episode["messages"][position]) is not None for episode, position in sources
        ),
        "skipped_turns": dict(skipped),
    }
    return rows, sources, report


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="SFT rows (.jsonl).")
    p.add_argument("trajectories", type=Path, nargs="+", help="eval_env trajectory files.")
    p.add_argument("--report", type=Path, default=None, help="Counts as JSON (default: OUT with .report.json).")
    p.add_argument("--allow-missing-reasoning", action="store_true", help="Format checks only: never train on it.")
    args = p.parse_args(argv)
    rows, _, report = convert(args.trajectories, args.allow_missing_reasoning)
    write_rows(args.out, rows)
    report_path = args.report or args.out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
