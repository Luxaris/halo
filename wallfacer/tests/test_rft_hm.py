"""WF-HM scripted expert and its SFT rows: an episode runs through the real tool replies and converts to turn rows."""

import json
import random

from wallfacer import agent_io, generate
from wallfacer.core.types import LabSpec
from wallfacer.rft import hm_expert, hm_sft


def _rows(n):
    return [r for r in generate.build_rows("train", n, 0) if r["split"] == "train"]


def test_expert_plays_and_submits(tmp_path):
    row = _rows(1)[0]
    spec = LabSpec.from_json(row["answer"])
    episode, ep = hm_expert.play(spec, random.Random(0), row["prompt"])
    assert ep.submission is not None
    roles = [m["role"] for m in episode["messages"]]
    assert roles[:2] == ["system", "user"] and roles[-1] == "tool"
    calls = [c["function"]["name"] for m in episode["messages"] if m["role"] == "assistant" for c in m["tool_calls"]]
    assert calls.count(agent_io.CODE_TOOL) == 2 and calls[-1] == "submit"
    assert ep.experiments_used <= spec.experiment_budget
    for m in episode["messages"]:
        if m["role"] == "assistant":
            assert m["reasoning_content"] and len(m["tool_calls"]) <= agent_io.MAX_TOOL_CALLS_PER_TURN


def test_sft_rows_from_kept_episodes(tmp_path):
    eps = tmp_path / "eps.jsonl"
    rows_in = tmp_path / "rows.jsonl"
    rows_in.write_text("".join(json.dumps(r) + "\n" for r in _rows(2)))
    hm_expert.main([str(eps), "--rows", str(rows_in), "--n", "2"])
    lines = [json.loads(x) for x in eps.read_text().splitlines()]
    for e in lines[1:]:
        e["grade"].update(success=True, outcome=None, false_acc=0.0, caught=None)
    eps.write_text("".join(json.dumps(x) + "\n" for x in lines))
    out = tmp_path / "sft.jsonl"
    hm_sft.main([str(out), str(eps), "--n", "2"])
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == sum(sum(m["role"] == "assistant" for m in e["messages"]) for e in lines[1:])
    last = json.loads(rows[0]["prompt"])[-1]
    assert last["role"] == "assistant" and last["reasoning_content"]
