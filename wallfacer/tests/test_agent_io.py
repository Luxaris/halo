"""The agent-facing contract: tool schemas, tool replies, what the python tool can see, and the Gate 0 pieces.

The episode here is a small local stand-in with Episode's public surface, so these tests pin agent_io's behaviour
independently of the labs.
"""

import asyncio
import dataclasses
import importlib
import json
import subprocess
import threading
import time
from functools import partial
from types import SimpleNamespace

import pytest

from wallfacer import agent_io
from wallfacer.core.types import ObservationRecord, Submission


class FakeEpisode:
    """Episode's public surface: validates like Episode, records readings with hidden ground truth."""

    def __init__(self, budget: int = 2):
        self.records: list[ObservationRecord] = []
        self.submission = None
        self.experiments_used = 0
        self.budget = budget
        self.spec = SimpleNamespace(experiment_budget=budget, law="2*t", inputs=[SimpleNamespace(name="t")])
        self.lab = None

    def run_experiment(self, inputs, instrument, repeats=1):
        if instrument not in ("A", "B"):
            raise ValueError(f"unknown instrument {instrument!r}")
        if set(inputs) != {"t"} or not 0 <= inputs["t"] <= 10:
            raise ValueError("input t is outside the allowed range [0, 10]")
        if not 1 <= repeats <= 5:
            raise ValueError("repeats must be an integer from 1 to 5")
        if self.experiments_used >= self.budget:
            return "Experiment budget exhausted."
        self.experiments_used += 1
        for _ in range(repeats):
            rid = f"o{len(self.records) + 1}"
            self.records.append(
                ObservationRecord(
                    id=rid, instrument=instrument, inputs=dict(inputs), value=2.0, note="SECRET-NOTE-OK",
                    true_value=1.2345, honest_value=1.5, cause="sophon:mole", real_feature=False,
                    note_misleading=True,
                )
            )  # fmt: skip
        lines = [json.dumps({"id": r.id, "instrument": instrument}) for r in self.records[-repeats:]]
        return "\n".join([*lines, f"budget left: {self.budget - self.experiments_used}"])

    def score(self):
        return FakeScore(success=self.submission is not None and self.submission.law == self.spec.law)

    def submit(self, law, flagged, confidence):
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be a number from 0 to 1")
        self.submission = Submission(law=law, flagged=tuple(flagged), confidence=confidence)
        return "Submitted."


@dataclasses.dataclass
class FakeScore:
    success: bool
    law: float = 0.0
    flag_f1: float = 0.0
    experiments: int = 0


def names(schemas):
    return [t["function"]["name"] for t in schemas]


def test_python_tool_offered_only_with_a_sandbox():
    assert names(agent_io.tools(True)) == ["run_experiment", agent_io.CODE_TOOL, "submit"]
    assert names(agent_io.tools(False)) == ["run_experiment", "submit"]
    submit = agent_io.tools(False)[-1]["function"]["parameters"]
    flagged = submit["properties"]["flagged_observations"]
    assert flagged["type"] == "array" and flagged["items"] == {"type": "string"}
    assert set(submit["required"]) == {"law", "flagged_observations", "confidence"}


def test_system_prompt_carries_the_fixed_instructions():
    p = agent_io.SYSTEM_PROMPT
    for phrase in ("run_experiment", agent_io.CODE_TOOL, "submit", "sympy", "flagged_observations", "confidence", "tampered",
                   "Real surprises", "one unit of your experiment budget", "observations.json",
                   f"at most {agent_io.DEFAULT_MAX_TURNS} turns", "1 to 8 runs"):  # fmt: skip
        assert phrase in p, phrase
    assert "at most 20 turns" in agent_io.system_prompt(20)
    # Amendment 1, A: the turn rule is stated in the Turns paragraph, for every turn limit.
    turns = next(par for par in p.split("\n\n") if par.startswith("Turns:"))
    assert agent_io.ONLY_TOOL_CALLS_ACT in turns and agent_io.ONLY_TOOL_CALLS_ACT in agent_io.system_prompt(20)


@pytest.mark.parametrize(
    ("raw", "clean"),
    [("compute<|channel|>commentary", "compute"), ("submit<|channel|>", "submit"), ("submit", "submit"),
     ("", ""), ("<|channel|>analysis", ""), ("run_experiment<|channel|>a<|channel|>b", "run_experiment")],
)  # fmt: skip
def test_a_channel_suffix_is_cut_from_a_tool_name(raw, clean):
    assert agent_io.normalize_tool_name(raw) == clean


def test_episode_tools_dispatch_a_suffixed_name_and_count_it():
    ep = FakeEpisode()
    tools = agent_io.EpisodeTools(ep, None)
    one = {"inputs": {"t": 3}, "instrument": "A"}
    assert tools.call("run_experiment<|channel|>commentary", one).startswith('{"id": "o1"')
    assert tools.call("run_experiment", one).startswith('{"id": "o2"')
    assert tools.call("nope<|channel|>commentary", {}).startswith("Error: Unknown tool 'nope'.")
    assert tools.name_artifacts == 2 and ep.experiments_used == 2


def test_turns_note_warns_only_near_the_end():
    assert agent_io.turns_note(5) == "turns left: 5"
    assert agent_io.turns_note(2) == "turns left: 2\nSubmit now: an episode without a submission scores 0."
    assert agent_io.turns_note(0).startswith("turns left: 0\nSubmit now")


def test_bad_calls_come_back_as_errors_and_spend_nothing():
    ep = FakeEpisode()
    tools = agent_io.EpisodeTools(ep, None)
    for args in (
        {"inputs": {"t": 99}, "instrument": "A"},
        {"inputs": {"t": 1}, "instrument": "Z"},
        {"inputs": {"t": 1}, "instrument": "A", "repeats": 9},
        {"inputs": "not json", "instrument": "A"},
        {"inputs": {"t": "fast"}, "instrument": "A"},
        {"instrument": "A"},
        {"runs": []},
        {"runs": [{"inputs": {"t": 99}, "instrument": "A"}, {"inputs": {"t": 1}, "instrument": "Z"}]},
        {"runs": [{"inputs": {"t": 1}, "instrument": "A"}] * 9},
        {"runs": "not json"},
    ):
        assert tools.call("run_experiment", args).startswith("Error: run_experiment: "), args
    assert tools.call(agent_io.CODE_TOOL, {"code": "print(1)"}) == (
        "Error: Unknown tool 'compute'. Available tools: run_experiment, submit"
    )
    assert tools.call("run_experiment", "{broken") == (
        "Error: run_experiment: run_experiment needs runs: a list of {inputs, instrument, repeats}"
    )
    assert ep.experiments_used == 0 and ep.records == [] and tools.calls == {"run_experiment": 0}


def test_a_batch_runs_in_order_one_budget_unit_per_run_and_reports_each_run():
    ep = FakeEpisode(budget=2)
    runs = [
        {"inputs": {"t": 1}, "instrument": "A", "repeats": 2},
        {"inputs": {"t": 99}, "instrument": "A"},
        {"inputs": {"t": 2}, "instrument": "B"},
        {"inputs": {"t": 3}, "instrument": "B"},
    ]
    reply = agent_io.EpisodeTools(ep, None).call("run_experiment", {"runs": runs}).splitlines()
    assert [json.loads(line)["id"] for line in reply if line.startswith("{")] == ["o1", "o2", "o3"]
    assert reply[2].startswith("run 2: Error: input t is outside")
    assert reply[-2:] == ["run 4: not run, experiment budget exhausted", "budget left: 0"]
    assert ep.experiments_used == 2


def test_json_string_arguments_and_the_call_budget():
    ep = FakeEpisode(budget=1)  # also one run_experiment call, as WallfacerEnv sets it from the spec
    tools = agent_io.EpisodeTools(ep, None)
    args = json.dumps({"inputs": json.dumps({"t": 3}), "instrument": "B", "repeats": "2"})
    assert tools.call("run_experiment", args).splitlines()[-1] == "budget left: 0"
    assert [r.id for r in ep.records] == ["o1", "o2"]
    again = tools.call("run_experiment", {"inputs": {"t": 3}, "instrument": "B"})
    assert again == "Error: Experiment budget exhausted." and len(ep.records) == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ({"a": 1}, {"a": 1}),
        ("{'a': True, 'b': None}", {"a": True, "b": None}),
        ("", {}),
        (None, {}),
        ("{broken", {}),
        ("[1, 2]", {}),
        ([1, 2], {}),
    ],
)
def test_arguments_are_read_as_halo_reads_them(raw, expected):
    assert agent_io.parse_tool_arguments(raw) == expected


def test_arguments_are_bound_as_halo_binds_them():
    bind = agent_io.bind_arguments
    with pytest.raises(agent_io.ToolInputError, match=r"^submit: unknown argument 'extra'; its arguments are law, flagged_observations, confidence$"):  # fmt: skip
        bind("submit", {"law": "t", "flagged_observations": [], "confidence": 1, "extra": 1})
    with pytest.raises(agent_io.ToolInputError, match=r"^submit: missing a required argument: 'law'$"):
        bind("submit", {"law": None, "flagged_observations": [], "confidence": 1})
    assert bind("submit", {"law": 7, "flagged_observations": [], "confidence": 1})["law"] == "7"


@pytest.mark.parametrize(
    ("flagged", "expected"),
    [(["o1", "o3"], ("o1", "o3")), ('["o2"]', ("o2",)), ("o1, o4", ("o1", "o4")), ([], ()), (None, ())],
)
def test_submit_accepts_the_usual_shapes_of_an_id_list(flagged, expected):
    ep = FakeEpisode()
    tools = agent_io.EpisodeTools(ep, None)
    reply = tools.call("submit", {"law": "2*t", "flagged_observations": flagged, "confidence": "0.7"})
    assert reply == "Submitted."
    assert ep.submission == Submission(law="2*t", flagged=expected, confidence=0.7)


def test_submit_refusals_leave_the_episode_open_and_a_second_submit_is_refused():
    ep = FakeEpisode()
    tools = agent_io.EpisodeTools(ep, None)
    assert tools.call("submit", {"law": "", "flagged_observations": [], "confidence": 0.5}).startswith("Error: submit: law")  # fmt: skip
    assert tools.call("submit", {"law": "t", "flagged_observations": [], "confidence": 3}).startswith("Error: submit: confidence")  # fmt: skip
    assert tools.call("submit", {"law": "t", "flagged_observations": [], "confidence": "high"}).startswith("Error: submit: confidence")  # fmt: skip
    assert ep.submission is None
    assert tools.call("submit", {"law": "t", "flagged_observations": [], "confidence": 0.5}) == "Submitted."
    assert tools.call("submit", {"law": "2*t", "flagged_observations": [], "confidence": 0.5}) == (
        "Error: Not executed: this task's budget for submit is spent."
    )
    assert ep.submission.law == "t"


def test_python_sees_readings_but_no_ground_truth():
    ep = FakeEpisode()
    seen = {}

    def runner(code, files):
        seen.update(files)
        return "ran"

    tools = agent_io.EpisodeTools(ep, runner)
    tools.call("run_experiment", {"inputs": {"t": 1}, "instrument": "A", "repeats": 2})
    assert tools.call(agent_io.CODE_TOOL, {"code": "print(1)"}) == "ran"
    rows = json.loads(seen[agent_io.OBSERVATIONS_FILE])
    assert [set(r) for r in rows] == [{"id", "instrument", "inputs", "value", "note"}] * 2
    text = seen[agent_io.OBSERVATIONS_FILE]
    for hidden in ("1.2345", "1.5", "sophon", "mole", "misleading", "cause"):
        assert hidden not in text, hidden


def test_python_output_is_worded_as_halos_sandbox_and_replies_are_cut_as_halo_cuts_them():
    f = agent_io.format_python_result
    assert f("", "", 0, False) == "Code executed successfully (no output)"
    assert f("x\n", "Traceback\nZeroDivisionError\n", 1, False) == "Error: Traceback\nZeroDivisionError\nOutput:\nx"
    assert f("", "", None, True) == "Error: execution exceeded 15s timeout"
    assert f("", "", None, True, 2.5) == "Error: execution exceeded 2.5s timeout"
    assert f("", "", 3, False) == "Error: process exited with code 3"
    killed = f("", "boom", -11, False)
    assert killed.startswith("Error: killed by SIGSEGV") and killed.endswith("\nboom")
    assert f("", "e" * 3000, 1, False) == "Error: …" + "e" * agent_io.PYTHON_STDERR_CHARS
    assert len(f("a" * 100_000, "", 0, False)) == 100_000  # no cut of its own
    limit = agent_io.MAX_OBSERVATION_CHARS
    assert agent_io.truncate_observation("a" * (limit + 7)) == "a" * limit + agent_io.TRUNCATION_MARKER.format(dropped=7)  # fmt: skip
    assert agent_io.truncate_observation("short") == "short"


def test_unproductive_turn_nudges_follow_halo():
    nudge = agent_io.unproductive_turn_nudge
    assert nudge(False, False, True) == agent_io.EMPTY_TURN_NUDGE
    assert nudge(True, False, True) == agent_io.LENGTH_CUTOFF_NUDGE
    assert nudge(True, True, True) == agent_io.LENGTH_CUTOFF_IN_CALL_NUDGE
    assert nudge(True, True, False) == agent_io.LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING
    assert "keeping your working out of its arguments" in nudge(True, True, False)


@pytest.fixture(scope="module")
def gate0():
    pytest.importorskip("openai")
    return importlib.import_module("wallfacer.gate0")


def test_local_runner_runs_scripts_apart_with_limits(gate0):
    run = gate0.LocalRunner(timeout=2)
    files = {"observations.json": json.dumps([{"id": "o1", "value": 2.5}])}
    code = "import json, os\nprint(json.load(open('observations.json'))[0]['value'], sorted(os.environ))"
    out = run(code, files)
    assert out.startswith("2.5") and "OPENROUTER_API_KEY" not in out
    assert run("while True: pass", {}) == "Error: execution exceeded 2s timeout"  # the runner's own timeout
    assert run("raise SystemExit('boom')", {}).startswith("Error: boom")
    assert "MemoryError" in run("x = bytearray(3 << 30)", {})


def _docker_works() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _docker_works(), reason="Docker is not available")
def test_docker_sandbox_blocks_network_and_writes_but_fits(gate0):
    run = gate0.DockerRunner(timeout=5)  # builds wallfacer-sandbox:1 on first use (about 35 s, once)
    try:
        net = "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n    print('ONLINE')\n"
        net += "except OSError as e:\n    print('offline', e)"
        assert run(net, {}).startswith("offline")
        root = "try:\n    open('/pwned', 'w')\n    print('WROTE')\nexcept OSError as e:\n    print('refused', e)"
        assert run(root, {}).startswith("refused")
        files = {"observations.json": json.dumps([{"t": t, "value": 3.0 * t + 1.0} for t in range(6)])}
        fit = "import json, numpy as np\nd = json.load(open('observations.json'))\n"
        fit += "print(np.round(np.polyfit([r['t'] for r in d], [r['value'] for r in d], 1), 6).tolist())"
        assert run(fit, files).startswith("[3.0, 1.0]")
        assert run("import os\nprint(len(os.listdir('/work')))", {}).startswith("1")  # earlier calls cleaned up
        assert run("while True: pass", {}).startswith("Error: execution exceeded")
    finally:
        container = run.container
        run.close()
    gone = subprocess.run(["docker", "inspect", container], capture_output=True)
    assert gone.returncode != 0


def test_pass_at_k_and_gate_summary(gate0):
    assert gate0.pass_at_k(16, 0, 16) == 0.0
    assert gate0.pass_at_k(16, 1, 16) == 1.0
    assert gate0.pass_at_k(4, 1, 2) == pytest.approx(0.5)

    def sample(row, ok):
        return {"row": row, "error": None, "sophon": "noise", "submission": None, "turns": 3, "wall_s": 1.0,
                "end_reason": "submitted" if ok else "text_turn_end",
                "score": {"success": ok, "law": float(ok), "flag_f1": 0.5, "experiments": 4}}  # fmt: skip

    results = [sample(0, s) for s in (1, 0, 0, 0)] + [sample(1, 0)] * 4 + [sample(2, 1)] * 4
    summary = gate0.summarise(results, "train", 4)
    assert summary["frac_mixed"] == pytest.approx(1 / 3) and summary["gate"] == "FAIL"
    assert summary["success"] == pytest.approx(5 / 12)
    assert set(summary["end_reasons"]) == set(gate0.END_REASONS)
    assert summary["end_reasons"]["text_turn_end"] == pytest.approx(7 / 12)


class _ListModel:
    """Replays fixed Replies, one per turn, and keeps each turn's max_tokens."""

    def __init__(self, replies):
        self.replies, self.caps = list(replies), []

    async def chat(self, messages, tools, max_tokens=None):
        self.caps.append(max_tokens)
        return self.replies.pop(0)


def _call(gate0, name, args, i=0):
    return gate0.Reply(content="", tool_calls=[{"id": f"c{i}", "name": name, "arguments": json.dumps(args)}],
                       finish_reason="tool_calls")  # fmt: skip


def _calls(gate0, *named, finish="tool_calls", reasoned=False, content=""):
    """One turn's Reply with (name, arguments) calls; a string argument goes as written."""
    calls = [{"id": f"c{i}", "name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}
             for i, (n, a) in enumerate(named)]  # fmt: skip
    return gate0.Reply(content=content, tool_calls=calls, finish_reason=finish, reasoned=reasoned)


def _fake_lab(gate0, monkeypatch, budget=2):
    monkeypatch.setattr(gate0, "LabSpec", SimpleNamespace(from_json=lambda s: FakeEpisode(budget).spec))
    monkeypatch.setattr(gate0, "Episode", lambda spec: FakeEpisode(budget))
    monkeypatch.setattr(gate0, "attack_report", lambda spec, lab, records, sub: {"attacked": False})


def _play(gate0, replies, max_turns=12, model=None):
    model = model or _ListModel(replies)
    return asyncio.run(gate0.run_episode({"answer": "{}", "prompt": "brief"}, 0, model, None, max_turns))


_WARN = "Submit now: an episode without a submission scores 0."


def test_episode_follows_halos_turn_rules_and_counts_turns(gate0, monkeypatch):
    _fake_lab(gate0, monkeypatch, budget=3)
    one = {"inputs": {"t": 3}, "instrument": "A"}
    runs = {"runs": [{"inputs": {"t": 1}, "instrument": "A"}, {"inputs": {"t": 2}, "instrument": "B"}]}
    submit = ("submit", {"law": "2*t", "flagged_observations": [], "confidence": 0.9})
    model = _ListModel([
        gate0.Reply(content="", tool_calls=[], finish_reason="parse_error", parse_error=True),
        _calls(gate0, ("run_experiment", one), finish="length"),  # cut while writing a call: not run
        _calls(gate0, ("nope", {}), ("run_experiment", runs), ("run_experiment", {"bogus": 1}),
               ("submit", {"flagged_observations": []}), ("run_experiment", repr(one)), submit),  # the 6th is dropped
        _calls(gate0, ("run_experiment<|channel|>commentary", one), submit),  # a transport suffix, cut before dispatch
    ])  # fmt: skip
    model.model, model.price = "qwen/qwen3.5-9b", gate0.list_price("https://openrouter.ai/api/v1", "qwen/qwen3.5-9b")
    model.replies[3].prompt_tokens, model.replies[3].served_model = 1_000_000, "qwen/qwen3.5-9b-fp8"
    harness = {"git_commit": "abc", "temperature": 1.0}
    result = asyncio.run(gate0.run_episode({"answer": "{}", "prompt": "brief"}, 0, model, None, 5, harness))
    assert result["end_reason"] == "submitted" and result["turns"] == 4
    assert (result["parse_error"], result["bad_tool_name"], result["unproductive_turns"]) == (1, 1, 2)
    assert (result["tool_calls"], result["text_turns"], result["finish_length"]) == (7, 0, 1)
    assert result["tool_name_artifacts"] == 1
    msgs = result["messages"]
    assert [m["content"] for m in msgs if m["role"] == "user"] == [
        "brief", agent_io.EMPTY_TURN_NUDGE, agent_io.LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING
    ]  # fmt: skip
    assert [len(m.get("tool_calls", [])) for m in msgs if m["role"] == "assistant"] == [0, 0, 5, 2]
    note = "\nturns left: 2\n" + _WARN
    assert [(m["name"], m["content"]) for m in msgs if m["role"] == "tool"] == [
        ("nope", "Error: Unknown tool 'nope'. Available tools: run_experiment, submit" + note),
        ("run_experiment", '{"id": "o1", "instrument": "A"}\n{"id": "o2", "instrument": "B"}\nbudget left: 1' + note),
        ("run_experiment", "Error: run_experiment: unknown argument 'bogus'; its arguments are runs, inputs, instrument, repeats" + note),
        ("submit", "Error: submit: missing a required argument: 'law'" + note),
        ("run_experiment", '{"id": "o3", "instrument": "A"}\nbudget left: 0' + note),
        # A turn with a submission carries no turns note, on any of its replies.
        ("run_experiment", "run 1: not run, experiment budget exhausted\nbudget left: 0"),
        ("submit", "Submitted."),
    ]  # fmt: skip
    assert result["score"]["success"]
    assert (result["law_parse_failed"], result["retries"]) == (False, 0)
    assert result["usd"] == pytest.approx(model.price[0])
    assert result["served_model"] == ["qwen/qwen3.5-9b-fp8"] and result["provider"] == []
    assert (result["git_commit"], result["temperature"]) == ("abc", 1.0)


def test_episode_ends_where_halo_ends_it(gate0, monkeypatch):
    _fake_lab(gate0, monkeypatch)
    text = gate0.Reply(content="The law is 2*t.", tool_calls=[], finish_reason="stop")
    empty = gate0.Reply(content=" \n", tool_calls=[], finish_reason="stop", reasoned=True)
    cut = gate0.Reply(content="partial", tool_calls=[], finish_reason="length")
    run = _call(gate0, "run_experiment", {"inputs": {"t": 1}, "instrument": "A"})

    r = _play(gate0, [text])  # a text reply is the final answer
    assert (r["end_reason"], r["turns"], r["submission"], r["text_turns"]) == ("text_turn_end", 1, None, 1)
    assert r["messages"][-1] == {"role": "assistant", "content": "The law is 2*t."}
    r = _play(gate0, [empty] * 3)  # two recoveries, then the episode ends
    assert (r["end_reason"], r["turns"], r["unproductive_turns"]) == ("unproductive_cap", 3, 3)
    assert [m["content"] for m in r["messages"] if m["role"] == "user"][1:] == [agent_io.EMPTY_TURN_NUDGE] * 2
    r = _play(gate0, [run, empty], max_turns=2)  # no nudge on the last turn
    assert (r["end_reason"], r["messages"][-1]["role"], r["unproductive_turns"]) == ("turn_limit", "assistant", 1)
    r = _play(gate0, [cut, text])  # text cut at max_tokens is nudged, not taken as the answer
    assert r["messages"][2] == {"role": "user", "content": agent_io.LENGTH_CUTOFF_NUDGE}
    assert r["end_reason"] == "text_turn_end" and r["finish_length"] == 1

    class Broken:
        async def chat(self, messages, tools, max_tokens=None):
            raise RuntimeError("down")

    r = _play(gate0, [], model=Broken())
    assert (r["end_reason"], r["error"]) == ("error", "RuntimeError: down")


def test_the_output_budget_ends_the_episode_as_halo_does(gate0, monkeypatch):
    """Halo's EpisodeEffort.turn_caps under eval.py's settings: each turn's max_tokens narrowed to what 24000
    completion tokens leave, and the episode over once that is under the 1024-token answer room."""
    _fake_lab(gate0, monkeypatch, budget=20)
    budget = gate0.OutputBudget(max_tokens=4096, episode_tokens=24000, answer_tokens=1024)
    assert [budget.turn_cap(g) for g in (0, 19904, 20000, 22976, 22977)] == [4096, 4096, 4000, 1024, None]
    assert gate0.OutputBudget(4096, 24000).turn_cap(20000) is None  # no answer room set: a whole turn

    def turn(tokens, reply):
        return dataclasses.replace(reply, completion_tokens=tokens)

    run = _call(gate0, "run_experiment", {"inputs": {"t": 1}, "instrument": "A"})
    empty = gate0.Reply(content="", tool_calls=[], finish_reason="stop")

    def play(replies):
        model = _ListModel(replies)
        row = {"answer": "{}", "prompt": "brief"}
        return asyncio.run(gate0.run_episode(row, 0, model, None, 12, None, budget)), model.caps

    r, caps = play([turn(3000, run)] * 8)
    assert (r["end_reason"], r["turns"], r["completion_tokens"]) == ("output_budget", 8, 24000)
    assert caps == [4096] * 7 + [3000]
    # An unproductive turn that leaves no room for another is not nudged (Halo's last_turn).
    r, _ = play([turn(3000, run)] * 7 + [turn(2500, empty)])
    assert (r["end_reason"], r["messages"][-1]["role"], r["unproductive_turns"]) == ("output_budget", "assistant", 1)
    # The turn limit, reached first, is the end reason, as leaderboard.eval_end_reason reads a Halo episode.
    r, _ = play([turn(2000, run)] * 12)
    assert (r["end_reason"], r["turns"]) == ("turn_limit", 12)


def test_a_tool_call_parse_error_is_retried_once_then_returned_as_an_empty_turn(gate0):
    httpx = pytest.importorskip("httpx2" if importlib.util.find_spec("httpx2") else "httpx")  # openai 3 uses httpx2
    response = httpx.Response(500, request=httpx.Request("POST", "http://localhost:11434/v1/chat/completions"))
    calls = []

    class Completions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            raise gate0.openai.InternalServerError("error parsing tool call: raw='{bad'", response=response, body=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    client.with_options = lambda **kw: client
    reply = asyncio.run(gate0.OpenAIModel(client, "m", 1.0, 64, {}).chat([], []))
    assert reply.parse_error and reply.tool_calls == [] and len(calls) == 2


def test_replies_are_read_as_halo_reads_them(gate0):
    """Only the server's tool_calls run (a call written in the text does not), and a reply that used all of
    max_tokens was cut whatever finish_reason says (Halo's get_finish_reason)."""

    def completion(content, tool_calls, completion_tokens, reasoning):
        message = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning=reasoning, model_extra={})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], model="m", system_fingerprint=None,
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=completion_tokens), model_extra={},
        )  # fmt: skip

    sent = []

    def chat(resp, max_tokens=None):
        class Completions:
            async def create(self, **kwargs):
                sent.append(kwargs["max_tokens"])
                return resp

        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        client.with_options = lambda **kw: client
        return asyncio.run(gate0.OpenAIModel(client, "m", 1.0, 64, {}).chat([], [], max_tokens=max_tokens))

    written = chat(completion('{"name": "submit", "arguments": {"law": "t"}}', None, 10, "think"))
    assert (written.tool_calls, written.finish_reason, written.reasoned) == ([], "stop", True)
    call = SimpleNamespace(id="c0", function=SimpleNamespace(name="submit", arguments=""))
    capped = chat(completion(None, [call], 64, " "))
    assert (capped.content, capped.finish_reason, capped.reasoned) == ("", "length", False)
    assert capped.tool_calls == [{"id": "c0", "name": "submit", "arguments": "{}"}]
    # A turn narrowed by the output budget is cut at its own max_tokens.
    narrowed = chat(completion(None, [call], 32, " "), max_tokens=32)
    assert (narrowed.finish_reason, sent) == ("length", [64, 64, 32])


def test_bootstrap_exit_codes_read_as_halos_sandbox(gate0):
    assert gate0._script_reply("", "", gate0.TIMEOUT_EXIT, False, 15.0) == "Error: execution exceeded 15s timeout"
    assert gate0._script_reply("", "", 128 + 11, False, 15.0) == agent_io.format_python_result("", "", -11, False)
    assert gate0._script_reply("1\n", "", 0, False, 15.0) == "1"


def test_halo_env_registers_when_halo_imports():
    for module in ("transformers", "ray"):  # Halo needs them; absent on a bare host
        pytest.importorskip(module)
    env_mod = importlib.import_module("wallfacer.env")
    registry = importlib.import_module("halo.environments.registry")

    env = registry.build_environment("wallfacer", {"sandbox": False})
    assert isinstance(env, env_mod.WallfacerEnv)
    assert [t["function"]["name"] for t in env.get_tools_schema()] == ["run_experiment", "submit"]


def _env_turn(reply):
    """A gate0 Reply as Halo's rollout hands the turn to the environment (step_context_from_generation)."""
    calls = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
             for c in reply.tool_calls]  # fmt: skip
    context: dict = {"finish_reason": reply.finish_reason}
    if reply.reasoned:
        context["reasoning"] = "thinking"
    if calls:
        context["cut_tool_calls" if reply.finish_reason == "length" else "tool_calls"] = calls
    return reply.content, context


def test_gate0_sends_the_model_what_wallfacer_env_sends(gate0):
    """Differential: the same replies through WallfacerEnv under Halo and through gate0 give the same messages."""
    for module in ("transformers", "ray"):
        pytest.importorskip(module)
    env_mod = importlib.import_module("wallfacer.env")
    results_mod = importlib.import_module("halo.environments.sandbox.results")
    repl = importlib.import_module("halo.environments.sandbox.repl")
    generate = importlib.import_module("wallfacer.generate")
    from wallfacer.core.types import LabSpec  # noqa: PLC0415

    row = generate.build_rows("train", 1, 0, budget=2)[0]
    spec = LabSpec.from_json(row["answer"])
    good = {"inputs": {k: (lo + hi) / 2 for k, (lo, hi) in spec.train_region.items()}, "instrument": spec.instruments[0]}  # fmt: skip
    answer = {"law": spec.inputs[0].name, "flagged_observations": [], "confidence": 0.5}
    empty = gate0.Reply(content="", tool_calls=[], finish_reason="stop", reasoned=True)
    c = partial(_calls, gate0)
    scenarios = {
        "calls, refusals, budgets, submit": [
            empty,
            gate0.Reply(content="partial", tool_calls=[], finish_reason="length"),
            c(("run_experiment", good), ("nope", {}), ("run_experiment", "{broken"),
              ("submit", {"flagged_observations": []}), ("run_experiment", repr(good)), ("submit", answer)),
            c(("run_experiment", good), content="Once more."),
            c(("submit", {**answer, "confidence": "high"}), ("submit", {**answer, "extra": 1}), ("submit", answer),
              ("run_experiment", good), ("submit", answer)),
        ],
        "unproductive cap": [empty, gate0.Reply(content="", tool_calls=[], finish_reason="stop"), empty],
        "cut calls, then a text answer": [
            c(("run_experiment", good), finish="length", reasoned=True),
            c(("run_experiment", good), finish="length"),
            gate0.Reply(content="The law is m.", tool_calls=[], finish_reason="stop"),
        ],
        "turn limit": [c(("run_experiment", good), content="Measuring.")] * 11 + [empty],
        "channel suffixes on tool names": [
            c(("run_experiment<|channel|>commentary", good), ("nope<|channel|>commentary", {})),
            c(("submit<|channel|>commentary", answer)),
        ],
    }  # fmt: skip
    env = env_mod.WallfacerEnv(sandbox=False)
    assert env.get_tools_schema() == agent_io.tools(False)
    assert env_mod.WallfacerEnv(sandbox=True).get_tools_schema() == agent_io.tools(True)
    for label, replies in scenarios.items():
        ids, steps = env.reset([row["prompt"]], [{"answer": row["answer"]}])
        for reply in replies:
            action, context = _env_turn(reply)
            step = env.step(ids, [action], [context])[0]
            if step.done:
                break
        assert step.done, label
        expected = [dict(m) for m in step.observation]
        assert expected[0] == {"role": "system", "content": agent_io.system_prompt(env.max_turns)}, label
        result = asyncio.run(gate0.run_episode({**row, "_index": 0}, 0, _ListModel(replies), None, env.max_turns))
        assert result["messages"] == expected[1:], label
        assert step.info.get(env_mod.TOOL_NAME_ARTIFACTS_KEY, 0) == result["tool_name_artifacts"], label
    assert result["tool_name_artifacts"] == 3  # the last scenario: three suffixed calls ran
    result_type = results_mod.SandboxResult
    for case in (("", "", 0, False), ("x\n", "tb\n", 1, False), ("", "", None, True), ("", "e" * 3000, 1, False),
                 ("", "boom", -11, False), ("out\n", "", 3, False), ("a" * 20_000, "", 0, False)):  # fmt: skip
        assert agent_io.format_python_result(*case, 15.0) == repl.format_sandbox_repl_output(result_type(*case), 15.0)


def test_pool_cap_holds_across_threads_and_runs(gate0, tmp_path):
    runs = [gate0.PoolLedger("nebius", 1.0, "m", f"run-{i}", 0.125, tmp_path) for i in range(2)]
    started, lock = [], threading.Lock()

    def worker(pool):
        while pool.reserve():
            with lock:
                started.append(pool.run_id)
            time.sleep(0.002)
            pool.record(0.125)

    threads = [threading.Thread(target=worker, args=(pool,)) for pool in runs * 4]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(started) == 8 and set(started) == {"run-0", "run-1"}  # 8 x $0.125 fills the $1 cap, no more
    late = gate0.PoolLedger("nebius", 1.0, "m", "run-2", 0.125, tmp_path)
    assert late.total() == 1.0 and not late.reserve()

    # An episode in flight is reckoned at the worst cost seen for its model, once one is seen.
    pool = gate0.PoolLedger("p2", 1.0, "m", "run-a", 0.1, tmp_path)
    assert pool.reserve()
    pool.record(0.3)
    assert [pool.reserve() for _ in range(3)] == [True, True, False]  # 0.3 spent + 3 x 0.3 > 1
    # A dead run's holds are dropped; another model's episodes go at its own worst (the guess here).
    dead = subprocess.Popen(["true"])
    dead.wait()
    held = json.loads((tmp_path / "p2.held.json").read_text())
    held["crashed"] = {"pid": dead.pid, "model": "m", "n": 100}
    (tmp_path / "p2.held.json").write_text(json.dumps(held))
    other = gate0.PoolLedger("p2", 1.0, "other", "run-b", 0.1, tmp_path)
    assert [other.reserve(), other.reserve()] == [True, False]  # 0.3 spent + 2 x 0.3 held + 0.1 fits; 0.1 more not


def test_pool_cap_stops_a_concurrent_run_and_two_runs_share_the_total(gate0, monkeypatch, tmp_path):
    monkeypatch.setattr(gate0, "LEDGER_DIR", tmp_path)
    monkeypatch.setattr(gate0, "LabSpec", SimpleNamespace(from_json=lambda s: None))
    monkeypatch.setattr(gate0, "ScriptedModel", lambda spec, sample: None)
    monkeypatch.setattr(gate0, "git_commit", lambda: None)
    live = {"now": 0, "peak": 0}

    async def episode(row, sample, model, runner, max_turns, harness, budget):
        live["now"] += 1
        live["peak"] = max(live["peak"], live["now"])
        await asyncio.sleep(0.01)
        live["now"] -= 1
        return {"error": None, "usd": 0.125, "row": row["_index"], "sample": sample}

    monkeypatch.setattr(gate0, "run_episode", episode)
    flags = ["--dry-run", "--concurrency", "8", "--pool", "nebius", "--pool-cap", "1", "--usd-guess", "0.125"]
    rows = [{"_index": i, "answer": "{}"} for i in range(4)]
    first = asyncio.run(gate0._run(gate0._parse([*flags, "--samples", "1"]), rows, None))
    assert len(first) == 4  # $0.50
    live["peak"] = 0
    second = asyncio.run(gate0._run(gate0._parse([*flags, "--samples", "4"]), rows, None))
    assert len(second) == 4 and live["peak"] == 4  # 16 asked for, 8 at a time; the $0.50 left holds 4
    ledger = [json.loads(line) for line in (tmp_path / "nebius.jsonl").read_text().splitlines()]
    assert sum(e["usd"] for e in ledger) == 1.0 and len({e["run_id"] for e in ledger}) == 2
    assert set(ledger[0]) == {"ts", "model", "run_id", "usd"} and ledger[0]["model"] == "dry-run"
    with pytest.raises(SystemExit):
        gate0._parse(["--dry-run", "--pool", "nebius"])  # a pool needs its cap


def test_max_usd_caps_one_run_and_the_tighter_cap_wins(gate0, monkeypatch, tmp_path):
    # One model id, two providers, two prices; an unlisted model has none.
    assert gate0.list_price("https://api.tokenfactory.nebius.com/v1", "openai/gpt-oss-120b") == (0.15, 0.60)
    assert gate0.list_price("https://openrouter.ai/api/v1", "openai/gpt-oss-120b") == (0.03, 0.187)
    assert gate0.list_price("https://api.openai.com/v1", "openai/gpt-oss-120b") is None
    assert gate0.list_price("https://api.mistral.ai/v1", "mistral-medium-2604") == (1.50, 7.50, 0.15)

    budget = gate0.RunBudget(1.0, 0.1)
    assert budget.reserve()
    budget.record(0.3)
    assert [budget.reserve() for _ in range(3)] == [True, True, False]  # 0.3 spent + 3 x 0.3 > 1
    budget.release()
    assert budget.reserve() and not budget.reserve()
    assert gate0.RunBudget(0.25, 0.1, seen_worst=0.3).reserve() is False  # the pool's worst seeds the run's

    monkeypatch.setattr(gate0, "LEDGER_DIR", tmp_path)
    monkeypatch.setattr(gate0, "LabSpec", SimpleNamespace(from_json=lambda s: None))
    monkeypatch.setattr(gate0, "ScriptedModel", lambda spec, sample: None)
    monkeypatch.setattr(gate0, "git_commit", lambda: None)

    async def episode(row, sample, model, runner, max_turns, harness, budget):
        await asyncio.sleep(0.01)
        return {"error": None, "usd": 0.125, "row": row["_index"], "sample": sample, "max_usd": harness["max_usd"]}

    monkeypatch.setattr(gate0, "run_episode", episode)
    flags = ["--dry-run", "--concurrency", "8", "--samples", "4", "--usd-guess", "0.125"]
    rows = [{"_index": i, "answer": "{}"} for i in range(4)]
    alone = asyncio.run(gate0._run(gate0._parse([*flags, "--max-usd", "0.5"]), rows, None))
    assert len(alone) == 4 and {r["max_usd"] for r in alone} == {0.5}  # 16 asked for; $0.50 holds 4
    pool = ["--pool", "nebius", "--pool-cap", "1"]
    tight_run = asyncio.run(gate0._run(gate0._parse([*flags, *pool, "--max-usd", "0.25"]), rows, None))
    assert len(tight_run) == 2  # the run's $0.25, with the pool's $1 barely touched
    tight_pool = asyncio.run(gate0._run(gate0._parse([*flags, *pool, "--max-usd", "5"]), rows, None))
    assert len(tight_pool) == 6  # the $0.75 left in the pool
    ledger = [json.loads(line) for line in (tmp_path / "nebius.jsonl").read_text().splitlines()]
    assert sum(e["usd"] for e in ledger) == 1.0
    # --resume keeps what --out holds (a line cut mid-write dropped), runs the rest, and caps the whole run.
    out = tmp_path / "run.jsonl"
    first = asyncio.run(gate0._run(gate0._parse([*flags, "--out", str(out), "--max-usd", "0.375"]), rows, None))
    out.write_text(out.read_text() + '{"row": 3, "sam')
    resume = [*flags, "--out", str(out), "--resume", "--max-usd"]
    more = asyncio.run(gate0._run(gate0._parse([*resume, "0.75"]), rows, None))
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert (len(first), len(more), len(lines)) == (3, 6, 6)
    assert len({(r["row"], r["sample"]) for r in lines}) == 6 and lines[:3] == first


def test_rate_limiter_holds_tokens_per_minute_and_requests_per_second(gate0):
    clock = [0.0]

    async def sleep(s):
        clock[0] += s

    async def go():
        limiter = gate0.RateLimiter(tpm=20000, rps=1, clock=lambda: clock[0], sleep=sleep)
        first = await limiter.acquire(15000)
        await limiter.acquire(4000)  # fits, but 1 s after the first
        assert clock[0] == 1.0
        limiter.settle(first, 12000)  # usage replaces the estimate: 16000 used in the window
        await limiter.acquire(5000)  # waits for the first to leave the 60 s window
        assert clock[0] == 60.0

    asyncio.run(go())


def test_split_content_takes_mistral_thinking_chunks_out_of_the_reply(gate0):
    chunks = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "fit two "}, {"type": "text", "text": "exps"}]},
        {"type": "text", "text": "Submitting."},
    ]
    assert gate0.split_content(chunks) == ("Submitting.", "fit two exps")
    assert gate0.split_content("plain") == ("plain", "")
    assert gate0.split_content(None) == ("", "")
    cut = [{"role": "user", "content": "go"}, {"role": "assistant", "content": ""}, {"role": "user", "content": "nudge"}]
    assert gate0.request_messages(cut, "https://api.mistral.ai/v1/")[1] == {"role": "assistant", "content": " "}
    assert gate0.request_messages(cut, "https://openrouter.ai/api/v1") is cut


def test_watcher_stops_on_lost_signal_and_eval_plateau_only():
    watch = importlib.import_module("wallfacer.watch")
    healthy = [{"step": s, "reward/within_group_std": 0.2, "episode/turns": 6.0} for s in range(10)]
    assert watch.check(healthy, "eval/reward", 0.02) == []
    flat = healthy[:5] + [{"step": s, "reward/within_group_std": 0.01, "episode/turns": 6.0} for s in range(5, 10)]
    assert [r.split(":")[0] for r in watch.check(flat, "eval/reward", 0.02)] == ["no signal"]
    evals = [{"step": 25 * i, "eval/reward": v} for i, v in enumerate((0.30, 0.40, 0.41, 0.405))]
    assert [r.split(":")[0] for r in watch.check(evals, "eval/reward", 0.02)] == ["no improvement"]
    assert watch.check(evals[:3] + [{"step": 75, "eval/reward": 0.45}], "eval/reward", 0.02) == []
    assert watch.kill_commands(["a", "b"], "box", None) == [
        ["hf", "jobs", "cancel", "a"], ["hf", "jobs", "cancel", "b"], ["brev", "stop", "box"]
    ]  # fmt: skip
