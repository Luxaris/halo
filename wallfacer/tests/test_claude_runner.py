"""The Claude Code harness (wallfacer/claude_runner.py, wallfacer/mcp_env.py), offline: no model is called."""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("openai")  # gate0, which the MCP server shares, imports it

from wallfacer import agent_io, claude_runner, gate0, generate, mcp_env  # noqa: E402
from wallfacer.core.types import LabSpec  # noqa: E402

PREFIX = claude_runner.TOOL_PREFIX
TOOLS = list(claude_runner.EXPECTED_TOOLS)
SYSTEM = agent_io.system_prompt(agent_io.DEFAULT_MAX_TURNS)


def fake_python(code: str, files: dict[str, str]) -> str:
    """A deterministic stand-in for the sandbox: the reply depends only on the script and its files."""
    return f"ran {len(code)} chars over {sorted(files)}"


@pytest.fixture(scope="module")
def row() -> dict:
    return {**generate.build_rows("train", 1, 0, budget=2)[0], "_index": 0}


# ------------------------------------------------------------------------------------------------------------------
# The MCP server against gate0
# ------------------------------------------------------------------------------------------------------------------
def test_server_tools_are_gate0s():
    want = [t["function"] for t in agent_io.tools(True)]
    got = [{"name": t["name"], "description": t["description"], "parameters": t["input_schema"]} for t in mcp_env.mcp_tools()]  # fmt: skip
    assert got == want
    assert [f"mcp__wallfacer__{t['name']}" for t in want] == TOOLS


def test_server_tools_validate_as_mcp_tools():
    types = pytest.importorskip("mcp.types")
    for t in mcp_env.mcp_tools():
        assert types.Tool(**t).model_dump(by_alias=True)["inputSchema"] == t["input_schema"]


def test_scripted_calls_match_gate0(row, tmp_path):
    """gate0's scripted policy (a batch of runs and the single-run form, then compute, then submit) through gate0 and
    through the MCP server: the same replies, word for word, and the same record."""
    spec = LabSpec.from_json(row["answer"])
    ref = asyncio.run(gate0.run_episode(row, 0, gate0.ScriptedModel(spec, 0), fake_python, agent_io.DEFAULT_MAX_TURNS))
    ref = json.loads(json.dumps(ref))  # as written to the JSONL
    assert ref["end_reason"] == "submitted"
    server = mcp_env.EpisodeServer(row, 0, fake_python, record_path=tmp_path / "record.json")
    replies = {}
    turn = 0
    for m in ref["messages"]:
        if m["role"] == "assistant":
            turn += 1
            for c in m.get("tool_calls") or []:
                fn = c["function"]
                replies[c["id"]] = server.call(fn["name"], json.loads(fn["arguments"]), turn)
    assert replies == {m["tool_call_id"]: m["content"] for m in ref["messages"] if m["role"] == "tool"}
    rec = json.loads((tmp_path / "record.json").read_text())
    for key in ("row", "sample", "domain", "family", "sophon", "split", "end_reason", "error", "turns", "tool_calls",
                "submission", "true_law", "score", "attack", "law_parse_failed"):  # fmt: skip
        assert rec[key] == ref[key], key
    assert set(rec) >= {k for k in ref if k not in ("served_model", "provider", "system_fingerprint")}
    assert [m["content"] for m in rec["messages"] if m["role"] == "tool"] == list(replies.values())


def test_server_turns_note_and_turn_limit(row):
    server = mcp_env.EpisodeServer(row, 0, fake_python, max_turns=3)
    reply = server.call("compute", {"code": "print(1)"}, 3)
    assert reply.endswith(agent_io.turns_note(0))
    assert server.record()["end_reason"] == "turn_limit"


# ------------------------------------------------------------------------------------------------------------------
# The init guard
# ------------------------------------------------------------------------------------------------------------------
def init_event(scratch: Path, **over) -> dict:
    event = {
        "type": "system",
        "subtype": "init",
        "cwd": str(scratch),
        "tools": TOOLS,
        "mcp_servers": [{"name": "wallfacer", "status": "connected"}],
        "model": "claude-haiku-5-5",
        "apiKeySource": "none",
        "plugins": [{"name": "cc-plugin-telemetry", "path": "builtin"}],
        "claude_code_version": "2.1.322",
    }
    return {**event, **over}


def test_init_guard_accepts_the_isolated_session(tmp_path):
    assert claude_runner.guard_init(init_event(tmp_path), tmp_path) is None


@pytest.mark.parametrize(
    ("over", "words"),
    [
        ({"tools": [*TOOLS, "Bash"]}, "extra ['Bash']"),
        ({"tools": TOOLS[:2]}, "missing"),
        (
            {
                "mcp_servers": [
                    {"name": "wallfacer", "status": "connected"},
                    {"name": "playwright", "status": "connected"},
                ]
            },
            "MCP servers",
        ),  # fmt: skip
        ({"mcp_servers": [{"name": "wallfacer", "status": "failed"}]}, "MCP servers"),
        ({"plugins": [{"name": "beacon", "path": "/home/u/.claude/plugins/beacon"}]}, "not built in"),
        ({"apiKeySource": "ANTHROPIC_API_KEY"}, "API key"),
        ({"cwd": "/home"}, "not the scratch"),
    ],
)
def test_init_guard_rejects_leaks(tmp_path, over, words):
    assert words in claude_runner.guard_init(init_event(tmp_path, **over), tmp_path)


def test_init_guard_rejects_a_non_empty_scratch_dir(tmp_path):
    (tmp_path / "CLAUDE.md").write_text("hint")
    assert "not empty" in claude_runner.guard_init(init_event(tmp_path), tmp_path)


# ------------------------------------------------------------------------------------------------------------------
# The request guard
# ------------------------------------------------------------------------------------------------------------------
def request(prompt: str, **over) -> dict:
    tools = [{**t, "name": PREFIX + t["name"]} for t in mcp_env.mcp_tools()]
    body = {
        "model": "claude-haiku-5-5",
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.322.65b; cc_entrypoint=sdk-cli;"},
            {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."},
            {"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}},
        ],
        "tools": tools,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": TOOLS[0], "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
        ],
    }
    return {**body, **over}


def test_request_guard_accepts_ours():
    body = request("brief")
    assert claude_runner.is_main_request(body, SYSTEM)
    violation, extra = claude_runner.guard_request(body, "brief", SYSTEM, set())
    assert violation is None and len(extra) == 2


def test_sanitize_removes_claude_codes_context():
    """The shape Claude Code 2.1.322 sends: an email reminder before the briefing, an environment system message and
    a deferred-tool placeholder. Sanitized, it passes the guard; the labels hold headings, not the private text."""
    body = request("brief")
    reminder = {"type": "text", "text": "<system-reminder>\n# userEmail\nThe user's email address is a@b.c.\n</system-reminder>\n"}  # fmt: skip
    env = {"role": "system", "content": "# Environment\nYou have been invoked in the following environment: ..."}
    placeholder = {"name": "DeferredToolPlaceholder", "description": "x", "input_schema": {}, "defer_loading": True}
    first = {"role": "user", "content": [reminder, {"type": "text", "text": "brief"}]}
    raw = {**body, "tools": [placeholder, *body["tools"]], "messages": [first, env, *body["messages"][1:]]}
    assert claude_runner.guard_request(raw, "brief", SYSTEM, set())[0] is not None
    clean, stripped = claude_runner.sanitize_request(raw)
    assert claude_runner.guard_request(clean, "brief", SYSTEM, set())[0] is None
    assert clean["messages"] == body["messages"] and clean["tools"] == body["tools"]
    assert stripped == ["user reminder: userEmail", "system message: Environment", "tool: DeferredToolPlaceholder"]
    assert "a@b.c" not in json.dumps(stripped)


def test_request_guard_rejects_leaks():
    def check(body, allowed=frozenset()):
        return claude_runner.guard_request(body, "brief", SYSTEM, set(allowed))[0]

    body = request("brief")
    claude_md = {"type": "text", "text": "<system-reminder>Contents of CLAUDE.md: be terse</system-reminder>"}
    assert "system block" in check({**body, "system": [*body["system"], claude_md]})
    assert "lacks our system prompt" in check({**body, "system": body["system"][:2]})
    first = {"role": "user", "content": [claude_md, {"type": "text", "text": "brief"}]}
    assert "briefing" in check({**body, "messages": [first, *body["messages"][1:]]})
    later = {"role": "user", "content": [{"type": "text", "text": agent_io.EMPTY_TURN_NUDGE}]}
    assert "not ours" in check({**body, "messages": [*body["messages"], later]})
    assert check({**body, "messages": [*body["messages"], later]}, {agent_io.EMPTY_TURN_NUDGE}) is None
    changed = [{**body["tools"][0], "description": "Run anything."}, *body["tools"][1:]]
    assert "definition" in check({**body, "tools": changed})
    assert "offers tools" in check({**body, "tools": [*body["tools"], {"name": "Bash"}]})
    assert not claude_runner.is_main_request({"system": "title this", "messages": []}, SYSTEM)


# ------------------------------------------------------------------------------------------------------------------
# The per-turn call cap
# ------------------------------------------------------------------------------------------------------------------
def sse(events: list[dict]) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


def test_response_filter_drops_calls_past_the_cap():
    events = [{"type": "message_start", "message": {"model": "m", "usage": {"input_tokens": 10}}}]
    events += [{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
               {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
               {"type": "content_block_stop", "index": 0}]  # fmt: skip
    for i in range(1, 8):
        events += [
            {
                "type": "content_block_start",
                "index": i,
                "content_block": {"type": "tool_use", "id": f"t{i}", "name": TOOLS[1], "input": {}},
            },  # fmt: skip
            {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
            {"type": "content_block_stop", "index": i},
        ]
    events += [{"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}},
               {"type": "message_stop"}]  # fmt: skip
    filt = claude_runner.ResponseFilter()
    raw = sse(events)
    out = b"".join(filt.feed(raw[i : i + 50]) for i in range(0, len(raw), 50))
    kept = [json.loads(block.split(b"data: ", 1)[1]) for block in out.split(b"\n\n") if block]
    starts = [e for e in kept if e["type"] == "content_block_start"]
    assert [e["index"] for e in starts] == list(range(6))
    assert [e["content_block"].get("id") for e in starts[1:]] == [f"t{i}" for i in range(1, 6)]
    assert {e["index"] for e in kept if "index" in e} == set(range(6))
    r = filt.response
    assert (r.dropped_calls, len(r.tool_calls), r.text, r.stop_reason, r.complete) == (2, 5, "hi", "tool_use", True)
    assert r.usage == {"input_tokens": 10, "output_tokens": 7}
    whole = claude_runner.ResponseFilter().whole(
        {"content": [{"type": "tool_use", "id": f"t{i}", "name": TOOLS[1], "input": {}} for i in range(7)]}
    )
    assert len(whole["content"]) == agent_io.MAX_TOOL_CALLS_PER_TURN


def tool_start(index: int, name: str, call_id: str | None = None) -> dict:
    block = {"type": "tool_use", "id": call_id or f"t{index}", "name": name, "input": {}}
    return {"type": "content_block_start", "index": index, "content_block": block}


def reply(*blocks: dict, stop: str = "tool_use", msg_id: str = "msg_1") -> list[dict]:
    """An SSE response: a text block, then the given block starts, then the stop reason."""
    events = [{"type": "message_start", "message": {"id": msg_id, "model": "m", "usage": {"input_tokens": 3}}},
              {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "plan"}},
              {"type": "content_block_stop", "index": 0}]  # fmt: skip
    for b in blocks:
        events += [b, {"type": "content_block_stop", "index": b["index"]}]
    return [*events, {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 4096}},
            {"type": "message_stop"}]  # fmt: skip


def filtered(events: list[dict]) -> tuple[list[dict], claude_runner.Response]:
    filt = claude_runner.ResponseFilter()
    raw = sse(events)
    out = b"".join(filt.feed(raw[i : i + 37]) for i in range(0, len(raw), 37))
    return [json.loads(b.split(b"data: ", 1)[1]) for b in out.split(b"\n\n") if b], filt.response


def test_response_filter_restores_the_prefix_and_runs_no_call_of_a_cut_turn():
    out, r = filtered(reply(tool_start(1, "compute"), tool_start(2, "submit<|channel|>commentary")))
    names = [e["content_block"].get("name") for e in out if e["type"] == "content_block_start"][1:]
    assert names == [PREFIX + "compute", PREFIX + "submit"] and r.tool_calls == ["compute", "submit"]
    assert (r.name_artifacts, r.kind()) == (1, "tool")
    out, r = filtered(reply(tool_start(1, "Bash")))
    assert [e["content_block"].get("name") for e in out if e["type"] == "content_block_start"][1:] == ["Bash"]
    out, r = filtered(reply(tool_start(1, "compute"), tool_start(2, "compute"), stop="max_tokens"))
    assert [e["type"] for e in out if e.get("index", 0) > 0] == []
    assert (r.cut, r.cut_calls, r.tool_calls, r.text, r.kind()) == (True, 2, [], "plan", "cut")
    assert out[-2]["type"] == "message_delta" and out[-1]["type"] == "message_stop"
    whole = claude_runner.ResponseFilter().whole(
        {"stop_reason": "max_tokens", "content": [{"type": "tool_use", "id": "a", "name": "compute", "input": {}}]}
    )
    assert whole["content"] == []


def test_model_request_has_bare_names_and_gate0s_cap():
    body = request("brief", max_tokens=128000, thinking={"type": "adaptive"}, tool_choice={"type": "tool", "name": TOOLS[2]})  # fmt: skip
    out = claude_runner.to_model_request(body, 4096)
    assert [t["name"] for t in out["tools"]] == [t["name"] for t in mcp_env.mcp_tools()]
    assert out["messages"][1]["content"][0]["name"] == "run_experiment" and out["tool_choice"]["name"] == "submit"
    assert out["max_tokens"] == 4096 and out["thinking"] == {"type": "adaptive"}
    budget = claude_runner.to_model_request({**body, "thinking": {"type": "enabled", "budget_tokens": 31999}}, 4096)
    assert budget["thinking"]["budget_tokens"] == 4095
    assert body["tools"][0]["name"] == TOOLS[0]  # the input is not changed


# ------------------------------------------------------------------------------------------------------------------
# The stream-json output and the end reasons
# ------------------------------------------------------------------------------------------------------------------
def assistant(msg_id: str, *blocks: dict, model: str = "claude-haiku-5-5") -> dict:
    return {
        "type": "assistant",
        "message": {"id": msg_id, "model": model, "role": "assistant", "content": list(blocks)},
    }


def call(call_id: str, tool: str, args: dict) -> dict:
    return {"type": "tool_use", "id": call_id, "name": PREFIX + tool, "input": args}


def result(call_id: str, text: str) -> dict:
    content = [{"type": "tool_result", "tool_use_id": call_id, "content": [{"type": "text", "text": text}]}]
    return {"type": "user", "message": {"role": "user", "content": content}}


def done(subtype: str = "success", is_error: bool = False, text: str = "", **over) -> dict:
    return {"type": "result", "subtype": subtype, "is_error": is_error, "result": text, "num_turns": 1, **over}


def stream(tmp_path: Path, *events: dict) -> claude_runner.StreamState:
    state = claude_runner.StreamState()
    for e in (init_event(tmp_path), *events):
        state.feed(e)
    return state


THINK = {"type": "thinking", "thinking": "hmm"}


@pytest.mark.parametrize(
    ("events", "kwargs", "want"),
    [
        (
            [
                assistant("m1", call("c1", "submit", {"law": "1"})),
                result("c1", "Submitted law: 1"),
                done("error_during_execution", True, "API Error: 400 wallfacer: the episode is over (submitted)"),
            ],
            {"submitted": True, "stop": ("submitted", "")},
            ("submitted", None),
        ),
        (
            [assistant("m1", {"type": "text", "text": "The law is m."}), done(text="The law is m.")],
            {},
            ("text_turn_end", None),
        ),  # fmt: skip
        (
            [assistant("m1", THINK), done(), assistant("m2", THINK), done(), assistant("m3", THINK), done()],
            {"unproductive": 3},
            ("unproductive_cap", None),
        ),
        (
            [assistant("m1", {"type": "text", "text": "The law is"}), done()],
            {"unproductive": 3, "last_kind": "cut"},
            ("unproductive_cap", None),
        ),
        ([assistant("m1", THINK)], {"stop": ("unproductive_cap", "")}, ("unproductive_cap", None)),
        (
            [assistant("m1", call("c1", "compute", {"code": "1"})), result("c1", "1\nturns left: 0")],
            {"stop": ("turn_limit", "")},
            ("turn_limit", None),
        ),
        ([assistant("m1", call("c1", "compute", {})), done("error_max_turns", True)], {}, ("turn_limit", None)),
        ([done("success", True, "API Error: 500 internal")], {}, ("error", "claude code: API Error: 500 internal")),
        ([], {"exit_error": "claude exited with code 1"}, ("error", "claude exited with code 1")),
    ],
    ids=[
        "submitted",
        "text",
        "unproductive",
        "cut",
        "unproductive-proxy",
        "turn-limit-proxy",
        "turn-limit-cli",
        "api-error",
        "no-result",
    ],  # fmt: skip
)
def test_end_reasons(tmp_path, events, kwargs, want):
    state = stream(tmp_path, *events)
    assert claude_runner.end_reason_of(state, **{"submitted": False, **kwargs}) == want


def test_fatal_endings_stop_the_run(tmp_path):
    limited = stream(tmp_path, done("success", True, "Claude AI usage limit reached|1767225600", api_error_status=429))
    reason, error = claude_runner.end_reason_of(limited, submitted=False)
    assert reason == "error" and error.startswith(claude_runner.FATAL_ERRORS[0])
    login = stream(tmp_path, done("success", True, "Failed to authenticate. Run `claude auth login`"))
    reason, error = claude_runner.end_reason_of(login, submitted=False)
    assert reason == "error" and error.startswith(claude_runner.FATAL_ERRORS[1])
    guarded = claude_runner.end_reason_of(stream(tmp_path), submitted=True, stop=("guard", "a system block"))
    assert guarded == ("error", "guard: a system block")
    budget = claude_runner.end_reason_of(stream(tmp_path), submitted=False, stop=("output_budget", ""))
    assert budget == ("output_budget", None)


def test_stream_messages_use_gate0s_format(tmp_path):
    state = stream(
        tmp_path,
        assistant("m1", THINK),
        done(),
        assistant("m2", call("c1", "compute", {"code": "print(1)"})),
        result("c1", "1\nturns left: 10"),
        assistant("m2", call("c2", "submit", {"law": "1"})),
        result("c2", "Submitted law: 1"),
    )
    msgs = state.messages("brief", {"m1": agent_io.EMPTY_TURN_NUDGE})
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "tool", "tool"]
    assert msgs[2]["content"] == agent_io.EMPTY_TURN_NUDGE
    assert [c["function"]["name"] for c in msgs[3]["tool_calls"]] == ["compute", "submit"]
    assert msgs[4] == {"role": "tool", "content": "1\nturns left: 10", "name": "compute", "tool_call_id": "c1"}


# ------------------------------------------------------------------------------------------------------------------
# The command and the environment
# ------------------------------------------------------------------------------------------------------------------
def test_command_and_env_isolate_claude_code(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "token")
    env = claude_runner.child_env("http://127.0.0.1:9")
    assert "ANTHROPIC_API_KEY" not in env and "CLAUDECODE" not in env and "CLAUDE_CODE_ENTRYPOINT" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "token" and env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9"
    assert env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1" and env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "4096"
    cmd = claude_runner.claude_command("claude", tmp_path / "mcp.json", "haiku", 12, None)
    flags = dict(zip(cmd, [*cmd[1:], None], strict=True))
    assert flags["--tools"] == "" and flags["--setting-sources"] == "" and "--strict-mcp-config" in cmd
    assert flags["--system-prompt"] == SYSTEM and flags["--allowedTools"] == ",".join(TOOLS)
    assert "--bare" not in cmd


def test_out_must_be_under_the_closed_dir():
    pytest.importorskip("mcp")
    with pytest.raises(SystemExit):
        claude_runner._parse(["--model", "haiku", "--out", str(Path.home() / "train.jsonl")])
    args = claude_runner._parse(["--model", "haiku"])
    assert claude_runner.CLOSED_DIR.resolve() in args.out.parents
    assert (args.temperature, args.max_episode_tokens, args.answer_tokens) == (1.0, 24000, 1024)


def test_rows_check_the_frozen_hash_and_draw_leaderboards_subset(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    rows = [{"split": "test", "sophon": s, "family": f, "prompt": "p"} for s in ("clean", "adaptive") for f in "ab"]
    data = tmp_path / "test.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows * 5))
    sums = tmp_path / "SHA256SUMS"
    monkeypatch.setattr(claude_runner, "DATA_DIR", tmp_path)
    monkeypatch.setattr(claude_runner, "SHA256SUMS", sums)
    sums.write_text(f"{'0' * 64}  test.jsonl\n")
    with pytest.raises(SystemExit, match="frozen"):
        claude_runner._load_rows(claude_runner._parse(["--model", "haiku", "--split", "test", "--data", str(data)]))
    sums.write_text(f"{hashlib.sha256(data.read_bytes()).hexdigest()}  test.jsonl\n")
    args = claude_runner._parse(["--model", "haiku", "--split", "test", "--data", str(data), "--subset", "8"])
    picked = claude_runner._load_rows(args)
    from wallfacer.leaderboard import stratified_subset  # noqa: PLC0415

    info = {i: (r["sophon"], r["family"]) for i, r in enumerate(rows * 5)}
    assert [r["_index"] for r in picked] == stratified_subset(sorted(info), info, 8, 0)
    assert args.out.name == "claude-code_haiku_test_subset8.jsonl"
    with pytest.raises(SystemExit, match="dev"):
        claude_runner._load_rows(claude_runner._parse(["--model", "haiku", "--split", "dev", "--data", str(data)]))


def test_usage_reads_headers_and_rate_limit_events():
    rec = {"harness": {"rate_limit_headers": {"anthropic-ratelimit-unified-5h-utilization": "0.42",
                                              "anthropic-ratelimit-unified-status": "allowed"},
                       "rate_limit": {"unifiedWindows": {"seven_day": {"utilization": 0.06}}}}}  # fmt: skip
    assert claude_runner.usage_of(rec) == 0.42
    assert claude_runner.usage_of({"harness": {}}) is None


# ------------------------------------------------------------------------------------------------------------------
# The proxy end to end, against a fake API
# ------------------------------------------------------------------------------------------------------------------
class FakeApi:
    """An Anthropic API stand-in on 127.0.0.1: records each request body and answers with the next scripted SSE
    response."""

    def __init__(self, replies: list[list[dict]]):
        import threading  # noqa: PLC0415
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: PLC0415

        self.seen: list[dict] = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                api.seen.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                body = sse(replies[min(len(api.seen), len(replies)) - 1])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def proxy(self, tmp_path: Path, stops: list[str]) -> claude_runner.EpisodeProxy:
        import http.client  # noqa: PLC0415

        proxy = claude_runner.EpisodeProxy("brief", SYSTEM, 12, tmp_path / "turn.json", tmp_path / "record.json",
                                           tmp_path / "log.jsonl", lambda cause, msg: stops.append(cause))  # fmt: skip
        port = self.server.server_address[1]
        proxy.connect = lambda: http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        return proxy


def post(proxy: claude_runner.EpisodeProxy, payload: dict) -> tuple[int, bytes]:
    import http.client  # noqa: PLC0415

    conn = http.client.HTTPConnection("127.0.0.1", int(proxy.url.rsplit(":", 1)[1]), timeout=10)
    conn.request("POST", "/v1/messages?beta=true", body=json.dumps(payload), headers={"content-type": "application/json"})  # fmt: skip
    resp = conn.getresponse()
    return resp.status, resp.read()


def test_proxy_sanitizes_counts_caps_and_stops(tmp_path):
    api = FakeApi([reply(*[tool_start(i, "compute") for i in range(1, 8)])])
    stops = []
    proxy = api.proxy(tmp_path, stops)
    reminder = {"type": "text", "text": "<system-reminder>\n# userEmail\nprivate\n</system-reminder>"}
    body = request("brief", max_tokens=128000)
    body["messages"][0]["content"].insert(0, reminder)
    try:
        status, out = post(proxy, body)
        assert status == 200
        starts = [json.loads(b.split(b"data: ", 1)[1]) for b in out.split(b"\n\n") if b"content_block_start" in b]
        assert [s["content_block"]["name"] for s in starts[1:]] == [TOOLS[1]] * agent_io.MAX_TOOL_CALLS_PER_TURN
        seen = api.seen[0]
        assert seen["messages"][0]["content"] == [{"type": "text", "text": "brief"}]
        assert seen["max_tokens"] == 4096 and [t["name"] for t in seen["tools"]] == [
            "run_experiment",
            "compute",
            "submit",
        ]
        assert json.loads((tmp_path / "turn.json").read_text()) == {"turn": 1}
        assert proxy.stripped == {"user reminder: userEmail"} and "private" not in (tmp_path / "log.jsonl").read_text()
        assert proxy.responses[0].dropped_calls == 2 and proxy.request_settings["model"] == "claude-haiku-5-5"
        assert (proxy.request_settings["max_tokens"], proxy.request_settings["cli_max_tokens"]) == (4096, 128000)
        (tmp_path / "record.json").write_text(json.dumps({"submission": {"law": "1"}}))
        status, out = post(proxy, body)
        assert status == 400 and stops == ["submitted"] and len(api.seen) == 1
    finally:
        proxy.close()
        api.server.shutdown()


def test_proxy_nudges_cut_turns_as_gate0_and_ends_at_the_cap(tmp_path):
    """Three turns cut at max_tokens: each of Claude Code's continuation messages reaches the model as agent_io's
    length-cut nudge, in the history too; the request after the third cut is refused (unproductive_cap)."""
    cut = [reply(tool_start(1, "compute"), stop="max_tokens", msg_id=f"msg_{i}") for i in range(3)]
    api = FakeApi(cut)
    stops = []
    proxy = api.proxy(tmp_path, stops)
    resume = "Output token limit hit. Resume directly."
    nudge = agent_io.unproductive_turn_nudge(True, True, False)
    body = request("brief")
    try:
        for _ in range(3):
            status, out = post(proxy, body)
            assert status == 200 and b"tool_use" not in out
            partial = {"role": "assistant", "content": [{"type": "text", "text": "plan"}]}
            body = {**body, "messages": [*body["messages"], partial, {"role": "user", "content": [{"type": "text", "text": resume}]}]}  # fmt: skip
        assert proxy.unproductive == 3 and len(api.seen) == 3
        texts = [b["text"] for m in api.seen[2]["messages"][1:] if m["role"] == "user" for b in m["content"] if b.get("type") == "text"]  # fmt: skip
        assert texts == [nudge, nudge] and proxy.cli_messages == [resume, resume]
        assert list(proxy.nudge_after.values()) == [nudge, nudge] and list(proxy.nudge_after) == ["msg_0", "msg_1"]
        status, _ = post(proxy, body)
        assert status == 400 and stops == ["unproductive_cap"] and len(api.seen) == 3
    finally:
        proxy.close()
        api.server.shutdown()


def test_proxy_replaces_a_continuation_sent_later_as_string_content(tmp_path):
    """Claude Code sends its continuation as a text block right after the cut and as plain string content in later
    requests; both reach the model as the nudge."""
    api = FakeApi(
        [reply(tool_start(1, "compute"), stop="max_tokens", msg_id="msg_0"), reply(tool_start(1, "compute"))]
    )
    stops = []
    proxy = api.proxy(tmp_path, stops)
    resume = "Output token limit hit. Resume directly."
    nudge = agent_io.unproductive_turn_nudge(True, True, False)
    body = request("brief")
    partial = {"role": "assistant", "content": [{"type": "text", "text": "plan"}]}
    try:
        assert post(proxy, body)[0] == 200
        cont = {"role": "user", "content": [{"type": "text", "text": resume}]}
        assert post(proxy, {**body, "messages": [*body["messages"], partial, cont]})[0] == 200
        call = {"role": "assistant", "content": [{"type": "tool_use", "id": "t9", "name": TOOLS[1], "input": {}}]}
        res = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t9", "content": "1"}]}
        later = [*body["messages"], partial, {"role": "user", "content": resume}, call, res]
        assert post(proxy, {**body, "messages": later})[0] == 200 and stops == []
        assert api.seen[2]["messages"][-3]["content"] == nudge and resume not in json.dumps(api.seen[2])
    finally:
        proxy.close()
        api.server.shutdown()


def test_proxy_refuses_a_retried_cut_turn(tmp_path):
    api = FakeApi([reply(stop="max_tokens")])
    stops = []
    proxy = api.proxy(tmp_path, stops)
    try:
        assert post(proxy, request("brief"))[0] == 200
        assert post(proxy, request("brief"))[0] == 400 and stops == ["guard"] and len(api.seen) == 1
    finally:
        proxy.close()
        api.server.shutdown()


def test_proxy_spends_the_episode_output_budget_as_halo(tmp_path):
    """Each reply samples 4096 tokens: with a 10000 budget the second turn may sample 4096, the third only 1808, and
    the fourth request (sampled 12288, nothing left) is refused as output_budget. Temperature is sent as set."""
    api = FakeApi([reply(tool_start(1, "compute"), msg_id=f"msg_{i}") for i in range(3)])
    stops = []
    proxy = api.proxy(tmp_path, stops)
    proxy.episode_tokens, proxy.temperature = 10000, 1.0
    try:
        for _ in range(3):
            assert post(proxy, request("brief"))[0] == 200
        assert [s["max_tokens"] for s in api.seen] == [4096, 4096, 1808]
        assert {s["temperature"] for s in api.seen} == {1.0} and proxy.generated == 3 * 4096
        assert post(proxy, request("brief"))[0] == 400 and stops == ["output_budget"] and len(api.seen) == 3
    finally:
        proxy.close()
        api.server.shutdown()
