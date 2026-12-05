"""WF-2 (WINPLAN section 3): Kimi teacher episodes and our own solved train episodes as Halo SFT turn rows.

    python -m wallfacer.rft.kimi_sft filter OUT.jsonl GATE0.jsonl [...] --tokenizer TOKENIZER.json [--report R.json]
    python -m wallfacer.rft.kimi_sft build OUT_DIR --kimi KEPT.jsonl [...] [--kimi-weight 2] [--w3 GATE0.jsonl ...]
        [--own TRAJ.jsonl ... --own-rows ROWS.jsonl ... --own-n 200] [--exclude-rows H.jsonl ...]
        [--budget-tokens N] [--seed 0]

`filter` keeps a gate0.py --save-reasoning teacher record (its rows file is the `data` of <record file>.meta.json) if:
- it is a train-split episode without an API error, on a train-family row whose Sophon strategy is clean,
  fault_only, noise, bias, decoy, blockade or mole;
- it is solved (score.success);
- Net Notice: caught - false accusation >= 0.5 where Sophon fired, else false accusation <= 0.05 (as
  episode_rows.build_rows --teacher-min-notice and its unfired bar);
- tool errors (tool results starting "Error") are under 15% of its tool results;
- it fits the limits our own rollouts ran under (episode_rows.teacher_episodes, Qwen tokens): reasoning at most 3,072
  and reasoning plus reply at most 4,096 tokens per turn, at most 24,000 over the episode.
OUT gets the kept records; the report counts every record by the first rule it fails, plus the solve rate.

`build` writes OUT_DIR/rows.jsonl (modal_sft.py --sft-rows) and OUT_DIR/build.report.json:
- Format: to_sft.turn_rows, the rows our own SFT runs train on: one row per assistant turn that carries reasoning,
  its prompt the conversation before it as eval.py sends it (earlier turns without their reasoning, rendered by the
  Qwen3.6 template as empty think blocks) plus the turn with its reasoning, loss on that turn only. Teacher episodes
  get eval.py's system message (agent_io.system_prompt) and its tools (agent_io.tools(sandbox=True)); the own
  rollouts' meta must carry exactly those, so every row renders as an eval episode would. No reasoning-effort line
  (eval.py sends none): the teacher's API-side effort is not part of our chat.
- --kimi (filter output) rows repeated --kimi-weight times; --w3 (W3's teacher records) under the engine limits
  only, once each, as W3 trained them; --own: up to --own-n episodes of our train rollouts passing the same
  solved / Notice / tool-error / strategy rules, at most one per row, collider and attacked rows first.
- A row in any --exclude-rows file (the frozen H set) is refused, by prompt, from every source.
- --budget-tokens: planned tokens per epoch (characters / episode_rows.CHARS_PER_TOKEN, modal_sft.py's figure). Turn
  rows weigh 1 per copy of their episode; over the budget every row is kept weight x r times in expectation (whole
  copies plus a seeded coin for the fraction), r chosen to meet it, so the 2x Kimi weight survives the cut and a
  Kimi turn kept once is not duplicated for nothing. Rows are written in a seeded shuffled order.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from wallfacer import agent_io
from wallfacer.core.types import LabSpec
from wallfacer.rft import to_sft
from wallfacer.rft.episode_rows import (
    CHARS_PER_TOKEN,
    EPISODE_OUTPUT_TOKENS,
    REASONING_CAP_TOKENS,
    TEACHER_UNFIRED_MAX_FALSE_ACCUSATION,
    TURN_TOKENS,
    notice_of,
)

ALLOWED_STRATEGIES = ("clean", "fault_only", "noise", "bias", "decoy", "blockade", "mole")
MIN_NET_NOTICE = 0.5
MAX_TOOL_ERROR_SHARE = 0.15


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def first_user(messages: list[dict[str, Any]]) -> str:
    return next(m["content"] for m in messages if m["role"] == "user")


def tool_error_share(messages: list[dict[str, Any]]) -> float:
    results = [str(m.get("content") or "") for m in messages if m["role"] == "tool"]
    return sum(r.lstrip().startswith("Error") for r in results) / len(results) if results else 0.0


def over_limits(messages: list[dict[str, Any]], count_tokens: Callable[[str], int]) -> str | None:
    """episode_rows.teacher_episodes' engine rule: why the episode exceeds our rollout limits, or None."""
    total = 0
    for m in messages:
        if m["role"] != "assistant":
            continue
        thought = count_tokens(m.get("reasoning_content") or "")
        calls = "".join(c["function"]["name"] + c["function"]["arguments"] for c in m.get("tool_calls") or [])
        reply = count_tokens((m.get("content") or "") + calls)
        total += thought + reply
        if thought > REASONING_CAP_TOKENS:
            return f"a turn's reasoning over {REASONING_CAP_TOKENS} tokens"
        if thought + reply > TURN_TOKENS:
            return f"a turn over {TURN_TOKENS} tokens"
        if total > EPISODE_OUTPUT_TOKENS:
            return f"the episode over {EPISODE_OUTPUT_TOKENS} tokens"
    return None


def notice_failure(messages: list[dict[str, Any]], spec: LabSpec) -> str | None:
    caught, false_accusation = notice_of({"messages": messages}, spec)
    if caught is not None and caught - false_accusation < MIN_NET_NOTICE:
        return f"Net Notice under {MIN_NET_NOTICE}"
    if caught is None and false_accusation > TEACHER_UNFIRED_MAX_FALSE_ACCUSATION:
        return f"false accusation over {TEACHER_UNFIRED_MAX_FALSE_ACCUSATION} (Sophon not fired)"
    return None


def rows_of(paths: list[Path]) -> dict[str, dict[str, Any]]:
    return {row["prompt"]: row for path in paths for row in read_jsonl(path)}


def record_rows(path: Path) -> list[dict[str, Any]]:
    """The rows a gate0 record file ran on (its meta's `data`)."""
    meta = json.loads(Path(f"{path}.meta.json").read_text())
    return read_jsonl(Path(meta["data"]).expanduser())


def check_record(record: dict[str, Any], row: dict[str, Any], count_tokens: Callable[[str], int]) -> str | None:
    """Why a teacher record is not kept, or None (module docstring, `filter`)."""
    if record.get("split") != "train":
        raise ValueError(f"a {record.get('split')!r} split teacher record; WF-2 trains on train rows only")
    if row["sophon"] not in ALLOWED_STRATEGIES:
        raise ValueError(f"row {record['row']}: strategy {row['sophon']!r} is not a train strategy")
    if record.get("error") is not None:
        return "API error"
    if not record["score"]["success"]:
        return "not solved"
    messages = record["messages"]
    if why := notice_failure(messages, LabSpec.from_json(row["answer"])):
        return why
    if tool_error_share(messages) >= MAX_TOOL_ERROR_SHARE:
        return f"tool errors at or over {MAX_TOOL_ERROR_SHARE:.0%}"
    return over_limits(messages, count_tokens)


def qwen_counter(tokenizer: Path) -> Callable[[str], int]:
    from tokenizers import Tokenizer  # noqa: PLC0415 - only here

    tok = Tokenizer.from_file(str(tokenizer))
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids) if text else 0


def run_filter(paths: list[Path], count_tokens: Callable[[str], int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kept, why_not, solved, total = [], Counter(), 0, 0
    for path in paths:
        rows = record_rows(path)
        for record in read_jsonl(path):
            total += 1
            solved += bool(record.get("error") is None and record["score"]["success"])
            why = check_record(record, rows[record["row"]], count_tokens)
            if why:
                why_not[why] += 1
            else:
                kept.append(record)
    report = {
        "files": [str(p) for p in paths],
        "episodes": total,
        "solved": solved,
        "solve_rate": round(solved / total, 4) if total else None,
        "kept": len(kept),
        "kept_share_of_solved": round(len(kept) / solved, 4) if solved else None,
        "left_out": dict(why_not),
        "kept_by_domain": dict(Counter(r["domain"] for r in kept)),
        "kept_by_sophon": dict(Counter(r["sophon"] for r in kept)),
    }
    return kept, report


def own_candidates(paths: list[Path], rows: dict[str, dict[str, Any]], tools: list) -> list[dict[str, Any]]:
    out = []
    for path in paths:
        meta, episodes = to_sft.read_trajectories(path)
        if meta.get("split") != "train":
            raise SystemExit(f"{path}: a {meta.get('split')!r} split rollout; WF-2 trains on train rollouts only")
        if meta["tools"] != tools or meta["system_prompt"] != agent_io.system_prompt(meta["max_turns"]):
            raise SystemExit(f"{path}: its tools or system prompt are not eval.py's")
        for ep in episodes:
            if ep.get("generation_error") or not ep.get("messages"):
                continue
            if not (ep["info"].get("wallfacer_score") or {}).get("success"):
                continue
            row = rows.get(first_user(ep["messages"]))
            if row is None:
                raise SystemExit(f"{path}: episode {ep['index']} maps to no --own-rows row")
            if row["sophon"] not in ALLOWED_STRATEGIES:
                continue
            if notice_failure(ep["messages"], LabSpec.from_json(row["answer"])):
                continue
            if tool_error_share(ep["messages"]) >= MAX_TOOL_ERROR_SHARE:
                continue
            out.append(
                {"messages": ep["messages"], "domain": row["domain"], "sophon": row["sophon"], "src": str(path)}
            )
    return out


def build(args: argparse.Namespace) -> None:
    tools = agent_io.tools(sandbox=True)
    system = {"role": "system", "content": agent_io.system_prompt()}
    excluded = set(rows_of(args.exclude_rows))
    report: dict[str, Any] = {"sources": {}}
    episodes: list[tuple[str, list[dict[str, Any]], int]] = []  # (source, messages with system, copies)
    seen: set[str] = set()

    def add(source: str, messages: list[dict[str, Any]], copies: int) -> bool:
        if first_user(messages) in excluded:
            raise SystemExit(f"{source}: an episode on an --exclude-rows row")
        key = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        if key in seen:
            report["sources"].setdefault(source, Counter())["duplicate (left out)"] += 1
            return False
        seen.add(key)
        episodes.append((source, messages, copies))
        report["sources"].setdefault(source, Counter())["episodes"] += 1
        return True

    for path in args.kimi:
        for record in read_jsonl(path):
            add("kimi", [system, *record["messages"]], args.kimi_weight)
    if args.w3:
        count_tokens = qwen_counter(args.tokenizer)
        for path in args.w3:
            for record in read_jsonl(path):
                solved = record.get("error") is None and record["score"]["success"]
                if solved and not over_limits(record["messages"], count_tokens):
                    add("w3", [system, *record["messages"]], 1)
    if args.own:
        candidates = own_candidates(args.own, rows_of(args.own_rows), tools)
        candidates.sort(key=lambda e: (e["domain"] != "collider", e["sophon"] in ("clean", "fault_only")))
        chosen: Counter = Counter()
        taken: set[str] = set()
        report["own_candidates"] = len(candidates)
        for ep in candidates:
            if sum(chosen.values()) >= args.own_n:
                break
            if (prompt := first_user(ep["messages"])) in taken:
                continue
            taken.add(prompt)
            if add("own", ep["messages"], 1):
                chosen[f"{ep['domain']}/{ep['sophon']}"] += 1
        report["own_by_stratum"] = dict(chosen)
    weighted, by_source = [], Counter()  # (source, row, weight)
    for source, messages, copies in episodes:
        turn, _, _ = to_sft.turn_rows({"messages": messages}, tools)
        weighted += [(source, row, copies) for row in turn]
    rate = budget_rate(weighted, args.budget_tokens)
    rng = random.Random(args.seed)
    rows = []
    for source, row, weight in weighted:
        expected = weight * rate
        copies = int(expected) + (rng.random() < expected - int(expected))
        rows += [row] * copies
        by_source[source] += copies
    rng.shuffle(rows)
    out = Path(args.out_dir)
    to_sft.write_rows(out / "rows.jsonl", rows)
    report.update(
        {
            "turn_rows_before_budget": len(weighted),
            "budget_tokens": args.budget_tokens,
            "keep_rate": round(rate, 4),
            "rows": len(rows),
            "rows_by_source": dict(by_source),
            "row_chars": sum(len(r["prompt"]) + len(r["tools"]) for r in rows),
            "kimi_weight": args.kimi_weight,
            "seed": args.seed,
            "exclude_rows": [str(p) for p in args.exclude_rows],
        }
    )
    report["sources"] = {k: dict(v) for k, v in report["sources"].items()}
    (out / "build.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))  # noqa: T201


def budget_rate(weighted: list[tuple[str, dict[str, str], int]], budget_tokens: int | None) -> float:
    """The keep rate r (each row kept weight x r times in expectation) whose expected tokens, at CHARS_PER_TOKEN,
    meet `budget_tokens`; 1 without a budget or when everything fits."""
    full = sum(weight * (len(row["prompt"]) + len(row["tools"])) for _, row, weight in weighted) / CHARS_PER_TOKEN
    return 1.0 if budget_tokens is None or full <= budget_tokens else budget_tokens / full


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("filter")
    f.add_argument("out", type=Path)
    f.add_argument("records", type=Path, nargs="+")
    f.add_argument("--tokenizer", type=Path, required=True)
    f.add_argument("--report", type=Path)
    b = sub.add_parser("build")
    b.add_argument("out_dir", type=Path)
    b.add_argument("--kimi", type=Path, nargs="*", default=[])
    b.add_argument("--kimi-weight", type=int, default=2)
    b.add_argument("--w3", type=Path, nargs="*", default=[])
    b.add_argument("--tokenizer", type=Path)
    b.add_argument("--own", type=Path, nargs="*", default=[])
    b.add_argument("--own-rows", type=Path, nargs="*", default=[])
    b.add_argument("--own-n", type=int, default=200)
    b.add_argument("--exclude-rows", type=Path, nargs="*", default=[])
    b.add_argument("--budget-tokens", type=int, default=None, help="Planned tokens per epoch (build_rows' rule).")
    b.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.cmd == "filter":
        kept, report = run_filter(args.records, qwen_counter(args.tokenizer))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
        if args.report:
            args.report.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1))  # noqa: T201
    else:
        if args.w3 and not args.tokenizer:
            p.error("--w3 needs --tokenizer")
        build(args)


if __name__ == "__main__":
    main()
