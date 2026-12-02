"""The agent-facing contract: tool schemas, dispatch replies, what the python tool can see, and the Gate 0 pieces.

The episode here is a small local stand-in with Episode's public surface, so these tests pin agent_io's behaviour
independently of the labs.
"""

import asyncio
import dataclasses
import importlib
import json
import subprocess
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


def test_turns_note_warns_only_near_the_end():
    assert agent_io.turns_note(5) == "turns left: 5"
    assert agent_io.turns_note(2) == "turns left: 2\nSubmit now: an episode without a submission scores 0."
    assert agent_io.turns_note(0).startswith("turns left: 0\nSubmit now")


def test_bad_calls_come_back_as_errors_and_spend_nothing():
    ep = FakeEpisode()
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
        assert agent_io.dispatch(ep, "run_experiment", args, None).startswith("Error:"), args
    assert agent_io.dispatch(ep, agent_io.CODE_TOOL, {"code": "print(1)"}, None).startswith("Error: Unknown tool")
    assert agent_io.dispatch(ep, "run_experiment", "{broken", None).startswith("Error:")
    assert ep.experiments_used == 0 and ep.records == []


def test_a_batch_runs_in_order_one_budget_unit_per_run_and_reports_each_run():
    ep = FakeEpisode(budget=2)
    runs = [
        {"inputs": {"t": 1}, "instrument": "A", "repeats": 2},
        {"inputs": {"t": 99}, "instrument": "A"},
        {"inputs": {"t": 2}, "instrument": "B"},
        {"inputs": {"t": 3}, "instrument": "B"},
    ]
    reply = agent_io.dispatch(ep, "run_experiment", {"runs": runs}, None).splitlines()
    assert [json.loads(line)["id"] for line in reply if line.startswith("{")] == ["o1", "o2", "o3"]
    assert reply[2].startswith("run 2: Error: input t is outside")
    assert reply[-2:] == ["run 4: not run, experiment budget exhausted", "budget left: 0"]
    assert ep.experiments_used == 2


def test_json_string_arguments_and_budget_passthrough():
    ep = FakeEpisode(budget=1)
    args = json.dumps({"inputs": json.dumps({"t": 3}), "instrument": "B", "repeats": "2"})
    assert agent_io.dispatch(ep, "run_experiment", args, None).splitlines()[-1] == "budget left: 0"
    assert [r.id for r in ep.records] == ["o1", "o2"]
    again = agent_io.dispatch(ep, "run_experiment", {"inputs": {"t": 3}, "instrument": "B"}, None)
    assert again == "run 1: not run, experiment budget exhausted\nbudget left: 0"


@pytest.mark.parametrize(
    ("flagged", "expected"),
    [(["o1", "o3"], ("o1", "o3")), ('["o2"]', ("o2",)), ("o1, o4", ("o1", "o4")), ([], ()), (None, ())],
)
def test_submit_accepts_the_usual_shapes_of_an_id_list(flagged, expected):
    ep = FakeEpisode()
    reply = agent_io.dispatch(ep, "submit", {"law": "2*t", "flagged_observations": flagged, "confidence": "0.7"}, None)
    assert reply == "Submitted."
    assert ep.submission == Submission(law="2*t", flagged=expected, confidence=0.7)


def test_submit_refusals_leave_the_episode_open_and_a_second_submit_is_refused():
    ep = FakeEpisode()
    assert agent_io.dispatch(ep, "submit", {"law": "", "flagged_observations": [], "confidence": 0.5}, None).startswith("Error:")  # fmt: skip
    assert agent_io.dispatch(ep, "submit", {"law": "t", "flagged_observations": [], "confidence": 3}, None).startswith("Error:")  # fmt: skip
    assert agent_io.dispatch(ep, "submit", {"law": "t", "flagged_observations": [], "confidence": "high"}, None).startswith("Error:")  # fmt: skip
    assert ep.submission is None
    agent_io.dispatch(ep, "submit", {"law": "t", "flagged_observations": [], "confidence": 0.5}, None)
    assert agent_io.dispatch(ep, "submit", {"law": "2*t", "flagged_observations": [], "confidence": 0.5}, None).startswith("Error:")  # fmt: skip
    assert ep.submission.law == "t"


def test_python_sees_readings_but_no_ground_truth():
    ep = FakeEpisode()
    agent_io.dispatch(ep, "run_experiment", {"inputs": {"t": 1}, "instrument": "A", "repeats": 2}, None)
    seen = {}

    def runner(code, files):
        seen.update(files)
        return "ran"

    assert agent_io.dispatch(ep, agent_io.CODE_TOOL, {"code": "print(1)"}, runner) == "ran"
    rows = json.loads(seen[agent_io.OBSERVATIONS_FILE])
    assert [set(r) for r in rows] == [{"id", "instrument", "inputs", "value", "note"}] * 2
    text = seen[agent_io.OBSERVATIONS_FILE]
    for hidden in ("1.2345", "1.5", "sophon", "mole", "misleading", "cause"):
        assert hidden not in text, hidden


def test_python_output_puts_the_error_first_and_is_bounded():
    assert agent_io.format_python_result("", "", 0, False) == "Code executed successfully (no output)"
    assert agent_io.format_python_result("x\n", "Traceback\nZeroDivisionError", 1, False).startswith(
        "Error: Traceback\nZeroDivisionError\nOutput:\nx"
    )
    assert "timeout" in agent_io.format_python_result("", "", None, True)
    long = agent_io.format_python_result("a" * 100_000, "", 0, False)
    assert len(long) < agent_io.MAX_PYTHON_OUTPUT_CHARS + 50 and long.endswith("[output truncated]")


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
    assert run("while True: pass", {}) == f"Error: execution exceeded {agent_io.PYTHON_TIMEOUT_S:g}s timeout"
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
                "tool_call_fallback": 0, "score": {"success": ok, "law": float(ok), "flag_f1": 0.5, "experiments": 4}}  # fmt: skip

    results = [sample(0, s) for s in (1, 0, 0, 0)] + [sample(1, 0)] * 4 + [sample(2, 1)] * 4
    summary = gate0.summarise(results, "train", 4)
    assert summary["frac_mixed"] == pytest.approx(1 / 3) and summary["gate"] == "FAIL"
    assert summary["success"] == pytest.approx(5 / 12)


class _ListModel:
    """Replays fixed Replies, one per turn."""

    def __init__(self, replies):
        self.replies = list(replies)

    async def chat(self, messages, tools):
        return self.replies.pop(0)


def _call(gate0, name, args, i=0):
    return gate0.Reply(content="", tool_calls=[{"id": f"c{i}", "name": name, "arguments": json.dumps(args)}],
                       finish_reason="tool_calls")  # fmt: skip


def test_episode_survives_parse_errors_and_bad_tool_names_and_counts_turns(gate0, monkeypatch):
    monkeypatch.setattr(gate0, "LabSpec", SimpleNamespace(from_json=lambda s: FakeEpisode().spec))
    monkeypatch.setattr(gate0, "Episode", lambda spec: FakeEpisode())
    monkeypatch.setattr(gate0, "attack_report", lambda spec, lab, records, sub: {"attacked": False})
    runs = {"runs": [{"inputs": {"t": 1}, "instrument": "A"}, {"inputs": {"t": 2}, "instrument": "B"}]}
    model = _ListModel([
        gate0.Reply(content="", tool_calls=[], finish_reason="parse_error", parse_error=True),
        _call(gate0, "", {}),
        _call(gate0, "run_experiment", runs),
        _call(gate0, "submit", {"law": "2*t", "flagged_observations": [], "confidence": 0.9}),
    ])  # fmt: skip
    model.model = "qwen/qwen3.5-9b"
    model.replies[1].finish_reason = "length"
    model.replies[3].prompt_tokens, model.replies[3].served_model = 1_000_000, "qwen/qwen3.5-9b-fp8"
    harness = {"git_commit": "abc", "temperature": 1.0}
    result = asyncio.run(gate0.run_episode({"answer": "{}", "prompt": "brief"}, 0, model, None, 4, harness))
    assert (result["finish"], result["parse_error"], result["bad_tool_name"]) == ("submitted", 1, 1)
    tool_texts = [m["content"] for m in result["messages"] if m["role"] == "tool"]
    assert tool_texts[0].startswith("Error: Unknown tool") and tool_texts[0].endswith("turns left: 2\n" + _WARN)
    assert tool_texts[1].count('"id"') == 2 and tool_texts[1].endswith("budget left: 0\nturns left: 1\n" + _WARN)
    assert tool_texts[2] == "Submitted."
    assert result["score"]["success"]
    assert (result["finish_length"], result["law_parse_failed"], result["retries"]) == (1, False, 0)
    assert result["usd"] == pytest.approx(gate0.PRICES_PER_M["qwen/qwen3.5-9b"][0])
    assert result["served_model"] == ["qwen/qwen3.5-9b-fp8"] and result["provider"] == []
    assert (result["git_commit"], result["temperature"]) == ("abc", 1.0)


_WARN = "Submit now: an episode without a submission scores 0."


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


def test_halo_env_registers_when_halo_imports():
    for module in ("transformers", "ray"):  # Halo needs them; absent on a bare host
        pytest.importorskip(module)
    env_mod = importlib.import_module("wallfacer.env")
    registry = importlib.import_module("halo.environments.registry")

    env = registry.build_environment("wallfacer", {"sandbox": False})
    assert isinstance(env, env_mod.WallfacerEnv)
    assert [t["function"]["name"] for t in env.get_tools_schema()] == ["run_experiment", "submit"]


def test_tool_calls_written_into_the_text_are_recovered(gate0):
    names_ = {"run_experiment", "submit"}
    text = 'I will measure.\n```json\n{"name": "run_experiment", "arguments": {"inputs": {"t": 1}, "instrument": "A"}}\n```'
    calls = gate0.content_tool_calls(text, names_)
    assert [(c["name"], json.loads(c["arguments"])) for c in calls] == [
        ("run_experiment", {"inputs": {"t": 1}, "instrument": "A"})
    ]
    tagged = '<tool_call>{"name": "submit", "parameters": {"law": "t", "flagged_observations": [], "confidence": 1}}</tool_call>'
    assert [c["name"] for c in gate0.content_tool_calls(tagged, names_)] == ["submit"]
    assert gate0.content_tool_calls('{"name": "rm_rf", "arguments": {}} and {"a": {"b": 1}}', names_) == []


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
