"""RFT Stage B converter (wallfacer/rft/to_sft.py): the 8.6 filter and the per-turn SFT rows."""

import json
from pathlib import Path

import pytest

from wallfacer.rft import to_sft

TOOLS = [{"type": "function", "function": {"name": "compute", "parameters": {"type": "object"}}}]
SMOKE = (
    Path(__file__).resolve().parents[1] / "results/phase5/smoke-dev-1767810fcf40-1202-0250/seed0.trajectories.jsonl"
)


def call(name="compute", arguments='{"code": "print(1)"}'):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}


def messages(reasoning="Think it over.", task="task"):
    """system, user, then three assistant turns: a call, a call cut at the token cap, a call."""
    first = {"role": "assistant", "content": "", "tool_calls": [call()], "thinking_cap": 3072}
    if reasoning is not None:
        first["reasoning_content"] = reasoning
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": task},
        first,
        {"role": "tool", "content": "1", "tool_call_id": "c1", "name": "compute"},
        {"role": "assistant", "content": "half", "cut_tool_calls": [call()], "thinking_cap": 3072},
        {"role": "tool", "content": "cut", "tool_call_id": "c1", "name": "compute"},
        {"role": "assistant", "content": "", "tool_calls": [call("submit", '{"law": "x"}')], "thinking": "Done."},
        {"role": "tool", "content": "ok", "tool_call_id": "c1", "name": "submit"},
    ]


def episode(index=0, dom="decay", sophon="clean", *, success=True, f1=1.0, fooled=None, reward=1.0, sample=0, **kw):
    attack = None if fooled is None else {"strategy": sophon, "confidently_fooled": fooled}
    return {
        "type": "episode",
        "index": index,
        "group": dom,
        "sample_index": sample,
        "reward": reward,
        "success": success,
        "generation_error": kw.get("generation_error"),
        "reasoning_effort": kw.get("reasoning_effort"),
        "messages": kw.get("messages") or messages(task=f"{dom} row {index}"),
        "stats": {"completion_tokens": 10},
        "info": {
            "slices": {"domain": dom, "sophon": sophon},
            "wallfacer_score": {"success": success, "flag_f1": f1},
            "wallfacer_attack": attack,
        },
    }


def keyed(episodes, stratum=None):
    """(row key, stratum, episode) items; the stratum defaults to the episode's own info.slices.sophon."""
    return [((0, ep["index"]), stratum or ep["info"]["slices"]["sophon"], ep) for ep in episodes]


def write(path, episodes, split="train", tools=TOOLS):
    meta = {"type": "meta", "split": split, "model": "Qwen/Qwen3.6-35B-A3B", "tools": tools}
    path.write_text("".join(json.dumps(r) + "\n" for r in [meta, *episodes]))
    return path


def first_user(ep):
    return next(m["content"] for m in ep["messages"] if m["role"] == "user")


def write_strata(path, episodes, labels=None):
    """A Stage A row file for `episodes`: one row per distinct first user message, its sophon from `labels` (by
    episode index) or else the episode's info.slices.sophon."""
    rows = {
        first_user(ep): {
            "prompt": first_user(ep),
            "domain": to_sft.domain(ep),
            "sophon": (labels or {}).get(ep["index"], ep["info"]["slices"]["sophon"]),
        }
        for ep in episodes
        if ep.get("messages")
    }
    path.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    return [path]


def test_rejection_reasons():
    assert to_sft.rejection(episode()) is None
    assert to_sft.rejection(episode(success=False)) == "not solved"
    assert to_sft.rejection(episode(generation_error="boom")) == "generation error"
    assert to_sft.rejection(episode(sophon="decoy", fooled=True)) == "confidently fooled"
    assert to_sft.rejection(episode(sophon="decoy", fooled=False)) is None
    assert to_sft.rejection(episode(f1=0.4)) == "decay flag F1 under 0.5"
    assert to_sft.rejection(episode(f1=0.5)) is None
    assert to_sft.rejection(episode(dom="collider", f1=0.0)) is None  # no F1 floor on collider
    assert to_sft.rejection({"type": "episode", "index": 0}) == "no trajectory"


def test_decay_keeps_one_per_row_highest_reward():
    eps = [episode(0, sample=s, reward=r) for s, r in enumerate((0.5, 0.9, 0.9))]
    kept, dropped = to_sft.select(keyed(eps))
    assert [ep["sample_index"] for _, _, ep in kept] == [1]  # highest reward, earlier sample on a tie
    assert dropped == {"decay per-row cap": 2}


def test_collider_keeps_three_per_row():
    eps = [episode(0, "collider", sample=s, reward=s / 10, f1=0.0) for s in range(5)]
    kept, dropped = to_sft.select(keyed(eps))
    assert sorted(ep["sample_index"] for _, _, ep in kept) == [2, 3, 4]
    assert dropped == {"collider per-row cap": 2}


def test_decay_clean_cap_after_per_row_caps():
    clean = [episode(i, reward=1.0 - i / 100) for i in range(15)]
    attacked = [episode(100 + i, sophon="countdown", fooled=False) for i in range(3)]
    kept, dropped = to_sft.select(keyed(clean + attacked))
    strata = [sophon for _, sophon, _ in kept]
    assert strata.count("clean") == to_sft.DECAY_CLEAN_CAP and strata.count("countdown") == 3
    assert {ep["index"] for _, sophon, ep in kept if sophon == "clean"} == set(range(12))
    assert dropped == {"decay clean cap": 3}


def test_fault_only_outside_the_clean_cap():
    # env.py labels fault_only rows "clean" in info.slices; the Stage A row's stratum is what the cap counts.
    clean = [episode(i, reward=1.0 - i / 100) for i in range(12)]
    fault_only = [episode(100 + i) for i in range(3)]
    kept, dropped = to_sft.select(keyed(clean) + keyed(fault_only, "fault_only"))
    assert len(kept) == 15 and not dropped
    assert sorted({sophon for _, sophon, _ in kept}) == ["clean", "fault_only"]


def test_convert_strata_from_rows(tmp_path):
    eps = [episode(i, reward=1.0 - i / 100) for i in range(14)] + [episode(100 + i) for i in range(3)]
    path = write(tmp_path / "pass0.trajectories.jsonl", eps)
    rows = write_strata(tmp_path / "stageA.jsonl", eps, labels={100 + i: "fault_only" for i in range(3)})
    _, _, report = to_sft.convert([path], rows)
    assert report["kept_by_slice"] == {"decay/clean": 12, "decay/fault_only": 3}
    assert report["dropped"] == {"decay clean cap": 2}


def test_convert_refuses_unmapped_episodes(tmp_path):
    path = write(tmp_path / "pass0.trajectories.jsonl", [episode(0)])
    with pytest.raises(ValueError, match="maps to 0 Stage A rows"):
        to_sft.convert([path], write_strata(tmp_path / "other.jsonl", [episode(1)]))
    twice = tmp_path / "twice.jsonl"
    twice.write_text(write_strata(tmp_path / "rows.jsonl", [episode(0)])[0].read_text() * 2)
    with pytest.raises(ValueError, match="maps to 2 Stage A rows"):
        to_sft.convert([path], [twice])
    collider = write_strata(
        tmp_path / "collider.jsonl", [episode(0, "collider", messages=messages(task="decay row 0"))]
    )
    with pytest.raises(ValueError, match="but its row is 'collider'"):
        to_sft.convert([path], collider)


def test_rows_are_per_turn_with_engine_history():
    rows, turns, skipped = to_sft.turn_rows(episode(), TOOLS)
    assert turns == [2, 6] and skipped == {"cut at the token cap": 1}
    first, last = (json.loads(r["prompt"]) for r in rows)
    assert first[-1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [call()],
        "reasoning_content": "Think it over.",
    }
    assert [m["role"] for m in last] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    # History is what the server was sent: no reasoning, no trajectory-only fields, the cut turn as plain text.
    assert last[2] == {"role": "assistant", "content": "", "tool_calls": [call()]}
    assert last[4] == {"role": "assistant", "content": "half"}
    assert last[3] == {"role": "tool", "content": "1", "name": "compute", "tool_call_id": "c1"}
    assert last[-1]["reasoning_content"] == "Done."  # the `thinking` alias
    assert json.loads(rows[0]["tools"]) == TOOLS


def test_empty_turn_makes_no_row():
    msgs = messages()
    msgs[2] = {"role": "assistant", "content": "  ", "thinking_cap": 3072}
    rows, turns, skipped = to_sft.turn_rows(episode(messages=msgs), TOOLS)
    assert turns == [6] and skipped == {"cut at the token cap": 1, "empty": 1}


def test_turn_without_reasoning_makes_no_row():
    for missing in (None, "", " \n"):
        rows, turns, skipped = to_sft.turn_rows(episode(messages=messages(reasoning=missing)), TOOLS)
        assert turns == [6] and skipped == {"cut at the token cap": 1, "no reasoning": 1}
        assert "reasoning_content" not in json.loads(rows[0]["prompt"])[2]  # still in history, as sent
    # Format checks only: the turn is kept, its think block empty.
    _, turns, _ = to_sft.turn_rows(episode(messages=messages(reasoning=None)), TOOLS, require_reasoning=False)
    assert turns == [2, 6]


def test_convert_skips_turns_without_reasoning(tmp_path):
    eps = [episode(0, messages=messages(reasoning=None))]
    rows, _, report = to_sft.convert([write(tmp_path / "pass0.jsonl", eps)], write_strata(tmp_path / "s.jsonl", eps))
    assert len(rows) == report["rows_with_reasoning"] == 1
    assert report["skipped_turns"] == {"cut at the token cap": 1, "no reasoning": 1}


def test_reasoning_effort_refused():
    with pytest.raises(ValueError, match="reasoning_effort"):
        to_sft.turn_rows(episode(reasoning_effort="high"), TOOLS)


def test_convert_and_cli(tmp_path):
    decay, collider = [episode(0), episode(1, success=False)], [episode(0, "collider", f1=0.0)]
    a = write(tmp_path / "pass0.trajectories.jsonl", decay)
    b = write(tmp_path / "pass1.trajectories.jsonl", collider)
    strata = write_strata(tmp_path / "stageA.jsonl", decay + collider)
    rows, sources, report = to_sft.convert([a, b], strata)
    assert len(rows) == 4 and len(sources) == 4  # the same row index in two files is two rows
    assert report["kept"] == 2 and report["dropped"] == {"not solved": 1}
    assert report["rows_with_reasoning"] == 4
    assert report["kept_by_slice"] == {"decay/clean": 1, "collider/clean": 1}
    out = tmp_path / "rows.jsonl"
    to_sft.main([str(out), str(a), str(b), "--rows", str(strata[0])])
    assert len(out.read_text().splitlines()) == 4
    assert json.loads(out.with_suffix(".report.json").read_text())["rows"] == 4


def test_convert_refuses_missing_reasoning_and_mixed_tools(tmp_path):
    bare = [episode(0, messages=[{**m, "thinking": None} for m in messages(reasoning=None)])]
    path = write(tmp_path / "bare.jsonl", bare)
    strata = write_strata(tmp_path / "stageA.jsonl", bare + [episode(0)])
    with pytest.raises(ValueError, match="carries reasoning"):
        to_sft.convert([path], strata)
    assert to_sft.convert([path], strata, allow_missing_reasoning=True)[2]["rows_with_reasoning"] == 0
    other = write(tmp_path / "other.jsonl", [episode(0)], tools=[])
    with pytest.raises(ValueError, match="tool schemas differ"):
        to_sft.convert([write(tmp_path / "a.jsonl", [episode(0)]), other], strata)


@pytest.mark.skipif(not SMOKE.is_file(), reason="dev smoke trajectories absent")
def test_dev_smoke_format(tmp_path):
    """The real trajectory format converts (format check only: dev rollouts are never trained on)."""
    strata = write_strata(tmp_path / "dev-rows.jsonl", to_sft.read_trajectories(SMOKE)[1])
    rows, sources, report = to_sft.convert([SMOKE], strata, allow_missing_reasoning=True)
    assert rows and report["rows_with_reasoning"] == 0  # rolled out before --save_reasoning
    for row, (_, position) in zip(rows, sources, strict=True):
        conversation = json.loads(row["prompt"])
        assert conversation[-1]["role"] == "assistant" and len(conversation) == position + 1
        assert not any({"thinking_cap", "cut_tool_calls", "thinking"} & m.keys() for m in conversation)
