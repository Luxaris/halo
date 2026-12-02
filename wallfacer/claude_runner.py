"""Wallfacer episodes played by Claude models through Claude Code (`claude -p`), on the logged-in claude.ai
subscription, for the leaderboard. Closed-model records are eval only: they go under CLOSED_DIR and nowhere else.

Parity with gate0.py and WallfacerEnv. Same as gate0: the system prompt (agent_io.system_prompt, passed with
--system-prompt), the briefing as the first user message, the tool names, descriptions and schemas, every tool reply
byte for byte (wallfacer/mcp_env.py runs agent_io.EpisodeTools, gate0's docker sandbox included), the turns note,
the 12-turn limit counted as gate0 counts it, at most 5 calls run per turn, 4096 output tokens per turn, the end of
the episode at a submission, a text reply as the final answer (text_turn_end), and the nudges after empty and
length-cut turns with their cap. The rules the runner enforces itself, closing gaps Claude Code leaves open:
- Turns. A turn is one model response, as in gate0. A local proxy between Claude Code and the API counts the
  responses, writes the current turn for the MCP server's turns note, and refuses a 13th request (turn_limit). It does
  not rely on Claude Code's --max-turns, which is passed too but counts per user message.
- Tool names. Claude Code names MCP tools mcp__wallfacer__<name>. The proxy strips the prefix from the tool
  definitions and the history in every request and puts it back on the model's calls in every response, so the model
  sees run_experiment, compute and submit, as the system prompt names them. A call name goes through agent_io's
  normalize_tool_name first (counted in tool_name_artifacts, as gate0 counts it).
- Output tokens. The proxy sets max_tokens to --max-tokens (4096, gate0's default and the primary table's compute
  match) on every request, and tells Claude Code the same cap (CLAUDE_CODE_MAX_OUTPUT_TOKENS). A thinking budget
  (budget_tokens) is clamped below the cap; adaptive thinking has none and is left as Claude Code sends it.
- The per-turn call cap and length cuts. From the first tool call on, the proxy holds a response back until its stop
  reason arrives. A turn cut at max_tokens loses all its calls, so none runs, as in gate0; any other turn loses the
  calls after the 5th, which are neither run nor answered and drop out of the history, as gate0 drops them.
- The end at a submission. The proxy refuses the request after a submission and the runner stops Claude Code, so
  the model gets no extra turn (Claude Code would otherwise ask the model to reply to the submit result).
- Unproductive turns (empty or cut at max_tokens). The proxy counts them as gate0 does. Claude Code answers a cut
  with a continuation message of its own; the proxy puts agent_io's length-cut nudge in its place (in that request
  and the history of every later one) and records Claude Code's text under harness.cli_messages. Claude Code ends a
  run on an empty reply; the runner keeps the session open (--input-format stream-json) and sends agent_io's nudge as
  the next user message. The turn after the last allowed unproductive one is refused (unproductive_cap). A request
  after a cut that carries no continuation message (Claude Code retrying the cut turn) breaks the guard.
- Claude Code's own context. Claude Code adds a system-reminder with the account's email to the first user message,
  a mid-conversation system message (working directory, OS, model name, today's date) and a deferred-tool
  placeholder tool. The proxy removes all three from every request before it reaches the model, and records what it
  removed (headings only) under harness.stripped.
The gaps that remain:
- Claude Code adds its own system blocks before ours (an SDK identity line and a billing header); the proxy allows
  only the blocks in ALLOWED_SYSTEM_BLOCKS and records them under harness.system_blocks.
- Sampling. Claude Code exposes no temperature and sends none, so the API default, 1.0, applies, which is our rule;
  adaptive thinking requires it anyway. The proxy records each run's settings as sent to the model under
  harness.request, with Claude Code's own max_tokens as cli_max_tokens (Claude Code 2.1.322 sends thinking
  {"type": "adaptive", "display": "updates"}, output_config {"effort": <model default>}, and context_management
  that keeps all thinking).
- Reasoning. Claude Code picks the thinking mode: adaptive thinking at its default effort for the model (medium for
  haiku); --effort passes Claude Code's --effort through. Thinking counts against the 4096 tokens, as reasoning does
  in gate0. With display "updates" the stream carries thinking summaries, so reasoning_chars is not comparable with
  gate0's.
- History after a cut. gate0 keeps the cut turn's text (no calls) in the history. Claude Code keeps a cut turn's text
  and thinking, and drops a cut turn that produced only thinking; the record's messages follow Claude Code.
- Unknown tool names and malformed arguments. gate0 answers an unknown tool with EpisodeTools' listing; Claude Code
  answers it itself, as it may answer arguments that fail the schema, before the call reaches the server. Such
  calls are not in tool_calls or bad_tool_name.
- Calls in one turn run in order, one at a time (the tools carry no read-only hint, so Claude Code does not run
  them in parallel), as in gate0. A call before a submit in the same turn gets the turns note, which gate0 leaves
  off; the model never reads replies of its last turn, so it sees no difference.
- API errors. gate0 retries a failed episode up to 3 times; Claude Code retries the API call itself and this runner
  does not rerun an episode. A rate limit or usage limit ends the run (exit code 2).
- usd_notional is Claude Code's own cost estimate; it is null when Claude Code is stopped before it reports one.

Isolation. Each episode runs in a fresh empty working directory, with no built-in tools (--tools ""), only the
wallfacer MCP server (--strict-mcp-config), no settings files (--setting-sources ""), no CLAUDE.md files
(CLAUDE_CODE_DISABLE_CLAUDE_MDS=1), no auto memory, no claude.ai MCP connectors and no slash commands. Not --bare,
which turns the subscription login off; ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN are removed from Claude Code's
environment, so no API key is billed. The guards abort an episode as an error when the init event lists any tool but
the three wallfacer tools, any MCP server but wallfacer, a plugin that is not built into Claude Code or an API-key
source, when the working directory is not the empty scratch directory, or when a request to the model carries a
system block, user text or tool definition that is not ours (CLAUDE.md text, a hook's or a skill's reminder, a
changed tool description).

    uv run --no-project --with mcp==2.3.0 --with openai --with numpy --with scipy --with sympy --with scikit-learn \\
        python -m wallfacer.claude_runner --model haiku --n 3 --samples 1
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import http.client
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from wallfacer import agent_io, gate0, mcp_env
from wallfacer.core.episode import Episode
from wallfacer.core.types import SUCCESS_THRESHOLD, LabSpec

logger = logging.getLogger("wallfacer.claude_runner")

REPO = Path(__file__).resolve().parents[1]
CLOSED_DIR = Path.home() / ".cache" / "wallfacer" / "leaderboard" / "closed"
RUNS_DIR = Path.home() / ".cache" / "wallfacer" / "claude-runs"
DEFAULT_DATA = Path.home() / ".cache" / "wallfacer" / "data" / "dev.jsonl"
UPSTREAM = "api.anthropic.com"
TOOL_PREFIX = f"mcp__{mcp_env.SERVER_NAME}__"
EXPECTED_TOOLS = tuple(TOOL_PREFIX + t["name"] for t in mcp_env.mcp_tools())
# System blocks Claude Code sends besides ours: the identity line the subscription requires and the billing header.
ALLOWED_SYSTEM_BLOCKS = (
    re.compile(r"x-anthropic-billing-header: [^\n]*"),
    re.compile(r"You are Claude Code, Anthropic's official CLI for Claude\."),
    re.compile(r"You are a Claude agent, built on Anthropic's Claude Agent SDK\."),
)
# Claude Code's environment for an episode: set, after every inherited ANTHROPIC_*, CLAUDE_CODE_* (bar the OAuth
# token), CLAUDECODE and OTEL_* variable is removed.
CHILD_ENV = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1",
    "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
    "CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY": "1",
    "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
}
KEEP_ENV = ("CLAUDE_CODE_OAUTH_TOKEN",)
RATE_LIMIT = re.compile(r"rate[ _-]?limit|usage limit|hit your (usage )?limit|limit (reached|exceeded)|\b429\b", re.I)
AUTH_FAILURE = re.compile(r"failed to authenticate|auth login|/login|oauth", re.I)
# Errors that end the run: no later episode can do better until a person acts.
FATAL_ERRORS = ("rate limit: ", "login: ")
EPISODE_TIMEOUT_S = 1800.0
# Output tokens per turn: the primary table is compute matched at gate0's default (BENCHMARK-DESIGN.md, 8.1).
MAX_TOKENS = 4096


class RunStopped(RuntimeError):
    """The subscription's rate or usage limit, or a lost login: no further episode may start. args[0] is the
    episode's record."""


# ------------------------------------------------------------------------------------------------------------------
# The guards
# ------------------------------------------------------------------------------------------------------------------
def guard_init(init: dict[str, Any], scratch: Path) -> str | None:
    """Why Claude Code's init event breaks isolation, or None. Checks the tools, the MCP servers, the plugins, the
    API-key source, the working directory and that the directory is still empty."""
    tools = sorted(init.get("tools") or [])
    if tools != sorted(EXPECTED_TOOLS):
        extra = sorted(set(tools) - set(EXPECTED_TOOLS))
        missing = sorted(set(EXPECTED_TOOLS) - set(tools))
        return f"init tools differ from the wallfacer set: extra {extra}, missing {missing}"
    servers = [(s.get("name"), s.get("status")) for s in init.get("mcp_servers") or []]
    if servers != [(mcp_env.SERVER_NAME, "connected")]:
        return f"init MCP servers are not exactly the connected wallfacer server: {servers}"
    foreign = [p.get("name") for p in init.get("plugins") or [] if p.get("path") != "builtin"]
    if foreign:
        return f"init lists plugins that are not built in: {foreign}"
    if init.get("apiKeySource") not in (None, "none"):
        return f"init apiKeySource is {init.get('apiKeySource')!r}: an API key, not the subscription login"
    if os.path.realpath(str(init.get("cwd"))) != os.path.realpath(scratch):
        return f"init cwd {init.get('cwd')!r} is not the scratch directory {str(scratch)!r}"
    if any(scratch.iterdir()):
        return f"the scratch directory is not empty: {sorted(p.name for p in scratch.iterdir())}"
    return None


def _texts(content: Any) -> list[str]:
    """The text of a message's content: a string, or its text blocks."""
    if isinstance(content, str):
        return [content]
    return [b.get("text", "") for b in content or [] if b.get("type") == "text"]


def _tool_result_text(block: dict[str, Any]) -> str:
    content = block.get("content")
    return "".join(_texts(content)) if not isinstance(content, str) else content


def is_main_request(body: Any, system_prompt: str) -> bool:
    """A model turn of the episode (ours: it has the wallfacer tools or our system prompt), not one of Claude Code's
    side requests (a title, a quota check)."""
    if not isinstance(body, dict):
        return False
    names = {t.get("name") for t in body.get("tools") or []}
    return bool(names & set(EXPECTED_TOOLS)) or system_prompt in _texts(body.get("system"))


def _headings(text: str) -> str:
    """A short label for a stripped context block: its markdown headings (never its text, which may be private)."""
    heads = re.findall(r"^#+ (.{1,60})", text, re.M)
    return ", ".join(heads) if heads else f"{len(text)} chars"


def sanitize_request(body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """(the request with Claude Code's own context removed, labels of what was removed). Claude Code adds a
    system-reminder to user messages (the account's email), a mid-conversation system message (working directory,
    OS, model name, date) and a deferred-tool placeholder; gate0's model sees none of these."""
    stripped: list[str] = []
    messages = []
    for m in body.get("messages") or []:
        content = m.get("content")
        if m.get("role") == "system":
            stripped.append(f"system message: {_headings(''.join(_texts(content)))}")
            continue
        if m.get("role") == "user" and isinstance(content, list):
            kept = []
            for b in content:
                if b.get("type") == "text" and b.get("text", "").lstrip().startswith("<system-reminder>"):
                    stripped.append(f"user reminder: {_headings(b['text'])}")
                else:
                    kept.append(b)
            m = {**m, "content": kept}
        messages.append(m)
    tools = []
    for t in body.get("tools") or []:
        if t.get("defer_loading") and t.get("name") == "DeferredToolPlaceholder":
            stripped.append("tool: DeferredToolPlaceholder")
        else:
            tools.append(t)
    out = {**body, "messages": messages}
    if "tools" in body:
        out["tools"] = tools
    return out, stripped


def guard_request(
    body: dict[str, Any], prompt: str, system_prompt: str, allowed_user_texts: set[str]
) -> tuple[str | None, list[str]]:
    """(why a main request breaks isolation or parity, or None; the system blocks besides ours). Every system block
    must be ours or allowed; the tools must be exactly ours, word for word; the first user message must be the
    briefing; any later user text must be one the runner sent or allowed (`allowed_user_texts`)."""
    blocks = _texts(body.get("system"))
    if system_prompt not in blocks:
        return "the request lacks our system prompt as a block of its own", blocks
    extra = [b for b in blocks if b != system_prompt]
    for b in extra:
        if not any(p.fullmatch(b.strip()) for p in ALLOWED_SYSTEM_BLOCKS):
            return f"the request carries a system block that is not ours: {b[:300]!r}", extra
    want = {TOOL_PREFIX + t["name"]: t for t in mcp_env.mcp_tools()}
    got = {t.get("name"): t for t in body.get("tools") or []}
    if set(got) != set(want):
        return f"the request offers tools {sorted(got)}, not {sorted(want)}", extra
    for name, tool in got.items():
        if (
            tool.get("description") != want[name]["description"]
            or tool.get("input_schema") != want[name]["input_schema"]
        ):
            return f"the request changes the definition of {name}", extra
    messages = body.get("messages") or []
    if not messages or messages[0].get("role") != "user" or "".join(_texts(messages[0].get("content"))) != prompt:
        return "the first user message is not the briefing alone", extra
    for m in messages[1:]:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        blocks_ = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
        for b in blocks_:
            if b.get("type") == "tool_result":
                if "<system-reminder>" in _tool_result_text(b):
                    return "a tool result carries a system-reminder", extra
                continue
            if b.get("type") != "text" or b.get("text") not in allowed_user_texts:
                return f"a user message carries content that is not ours: {json.dumps(b)[:300]}", extra
    return None, extra


# ------------------------------------------------------------------------------------------------------------------
# The API proxy: counts turns, applies gate0's per-turn rules, enforces the turn limit and the guards
# ------------------------------------------------------------------------------------------------------------------
OUR_NAMES = tuple(t["name"] for t in mcp_env.mcp_tools())


def model_tool_name(name: str) -> str:
    """The name the model sees: ours without Claude Code's MCP prefix."""
    bare = name.removeprefix(TOOL_PREFIX)
    return bare if bare != name and bare in OUR_NAMES else name


def cli_tool_name(name: str) -> str:
    """The name Claude Code needs for a call the model made: ours (after agent_io's shared name normalization)
    with the MCP prefix; any other name as is, for Claude Code to refuse."""
    bare = agent_io.normalize_tool_name(name)
    return TOOL_PREFIX + bare if bare in OUR_NAMES else name


def to_model_request(body: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    """The request as the model gets it: tool names without the MCP prefix, in the definitions and the history, and
    gate0's output cap. A thinking budget is clamped under the cap; adaptive thinking has none and is left as is."""
    out = {**body, "max_tokens": max_tokens}
    if "tools" in body:
        out["tools"] = [{**t, "name": model_tool_name(t.get("name", ""))} for t in body["tools"]]
    choice = body.get("tool_choice")
    if isinstance(choice, dict) and choice.get("name"):
        out["tool_choice"] = {**choice, "name": model_tool_name(choice["name"])}
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and isinstance(thinking.get("budget_tokens"), int):
        out["thinking"] = {**thinking, "budget_tokens": min(thinking["budget_tokens"], max_tokens - 1)}
    messages = []
    for m in body.get("messages") or []:
        if m.get("role") == "assistant" and isinstance(m.get("content"), list):
            content = [
                {**b, "name": model_tool_name(b.get("name", ""))} if b.get("type") == "tool_use" else b
                for b in m["content"]
            ]
            m = {**m, "content": content}
        messages.append(m)
    out["messages"] = messages
    return out


@dataclass
class Response:
    """One model response as the proxy relayed it (after gate0's per-turn rules)."""

    id: str | None = None
    model: str | None = None
    stop_reason: str | None = None
    text: str = ""
    thinking_chars: int = 0
    tool_calls: list[str] = field(default_factory=list)  # the calls passed on to Claude Code, as the model named them
    dropped_calls: int = 0  # calls past the per-turn cap
    cut_calls: int = 0  # calls in a turn cut at max_tokens (none of them runs)
    name_artifacts: int = 0  # kept calls whose name agent_io's normalization changed
    usage: dict[str, int] = field(default_factory=dict)
    complete: bool = False

    @property
    def cut(self) -> bool:
        return self.stop_reason == "max_tokens"

    def kind(self) -> str:
        """As gate0 sorts a turn: "cut" (at max_tokens), "tool" (calls run), "text" (a text reply) or "empty"."""
        if self.cut:
            return "cut"
        if self.tool_calls:
            return "tool"
        return "text" if self.text.strip() else "empty"


def _is_tool_start(data: dict[str, Any]) -> bool:
    return data.get("type") == "content_block_start" and (data.get("content_block") or {}).get("type") == "tool_use"


class ResponseFilter:
    """Rewrites one streamed (SSE) or JSON response by gate0's per-turn rules before Claude Code reads it. From the
    first tool_use block on, content is held back until the stop reason arrives; then a turn cut at max_tokens loses
    all its calls (gate0 runs none), any other loses the calls after the first `max_calls` (gate0 drops them
    unanswered), later blocks are renumbered, and the kept calls get Claude Code's MCP prefix back. Collects the
    Response summary on the way."""

    def __init__(self, max_calls: int = agent_io.MAX_TOOL_CALLS_PER_TURN):
        self.max_calls = max_calls
        self.response = Response()
        self.held: list[dict[str, Any]] | None = None
        self.dropped: set[int] = set()
        self.buffer = b""

    def _note(self, data: dict[str, Any]) -> None:
        r = self.response
        delta = data.get("delta") or {}
        if delta.get("type") == "text_delta":
            r.text += delta.get("text", "")
        elif delta.get("type") == "thinking_delta":
            r.thinking_chars += len(delta.get("thinking", ""))
        block = data.get("content_block") or {}
        if data.get("type") == "content_block_start" and block.get("type") == "text":
            r.text += block.get("text", "")
        elif data.get("type") == "content_block_start" and block.get("type") == "thinking":
            r.thinking_chars += len(block.get("thinking", ""))

    def _release(self) -> list[dict[str, Any]]:
        r, held, self.held = self.response, self.held or [], None
        kept = 0
        for d in filter(_is_tool_start, held):
            if r.cut:
                self.dropped.add(d["index"])
                r.cut_calls += 1
            elif kept >= self.max_calls:
                self.dropped.add(d["index"])
                r.dropped_calls += 1
            else:
                kept += 1
                name = d["content_block"].get("name", "")
                r.tool_calls.append(agent_io.normalize_tool_name(name))
                r.name_artifacts += r.tool_calls[-1] != name
        out = []
        for d in held:
            if d["index"] in self.dropped:
                continue
            if _is_tool_start(d):
                block = d["content_block"]
                d = {**d, "content_block": {**block, "name": cli_tool_name(block.get("name", ""))}}
            self._note(d)
            out.append({**d, "index": d["index"] - sum(1 for x in self.dropped if x < d["index"])})
        return out

    def event(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        """One SSE event's data in; the events to pass on, rewritten (none while content is held)."""
        r, kind = self.response, data.get("type")
        if kind == "message_start":
            msg = data.get("message") or {}
            r.id, r.model = msg.get("id"), msg.get("model")
            r.usage.update({k: v for k, v in (msg.get("usage") or {}).items() if isinstance(v, int)})
        elif kind in ("content_block_start", "content_block_delta", "content_block_stop"):
            if self.held is None and _is_tool_start(data):
                self.held = []
            if self.held is not None:
                self.held.append(data)
                return []
            self._note(data)
        elif kind == "message_delta":
            r.stop_reason = (data.get("delta") or {}).get("stop_reason") or r.stop_reason
            r.usage.update({k: v for k, v in (data.get("usage") or {}).items() if isinstance(v, int)})
            return [*self._release(), data]
        elif kind == "message_stop":
            r.complete = True
        return [data]

    def feed(self, chunk: bytes) -> bytes:
        """SSE bytes in, rewritten SSE bytes out (whole events only; a partial event waits for the next chunk)."""
        self.buffer += chunk.replace(b"\r\n", b"\n")
        out = []
        while b"\n\n" in self.buffer:
            raw, self.buffer = self.buffer.split(b"\n\n", 1)
            data_lines = [line[5:].lstrip() for line in raw.split(b"\n") if line.startswith(b"data:")]
            try:
                data = json.loads(b"\n".join(data_lines)) if data_lines else None
            except ValueError:
                data = None
            if not isinstance(data, dict):
                out.append(raw + b"\n\n")
                continue
            for new in self.event(data):
                out.append(
                    raw + b"\n\n" if new is data else f"event: {new['type']}\ndata: {json.dumps(new)}\n\n".encode()
                )
        return b"".join(out)

    def whole(self, body: dict[str, Any]) -> dict[str, Any]:
        """A non-streamed response, rewritten."""
        events = self.event({"type": "message_start", "message": {**body, "content": []}})
        for i, block in enumerate(body.get("content") or []):
            events += self.event({"type": "content_block_start", "index": i, "content_block": block})
        events += self.event({"type": "message_delta", "delta": {"stop_reason": body.get("stop_reason")}, "usage": {}})
        self.response.complete = True
        return {**body, "content": [e["content_block"] for e in events if e["type"] == "content_block_start"]}


class EpisodeProxy:
    """A local HTTP proxy to api.anthropic.com for one episode (Claude Code reaches it through ANTHROPIC_BASE_URL).
    Logs every main request body as sent to the model (never a header) to `log_path`, writes the turn count to
    `turn_file`, counts unproductive turns as gate0 does, and calls `on_stop(cause, message)` once when the episode
    must end: "submitted", "unproductive_cap", "turn_limit", "guard" or "rate_limit"."""

    def __init__(self, prompt: str, system_prompt: str, max_turns: int, turn_file: Path, record_file: Path,
                 log_path: Path, on_stop, max_tokens: int = MAX_TOKENS):  # fmt: skip
        self.prompt, self.system_prompt, self.max_turns = prompt, system_prompt, max_turns
        self.turn_file, self.record_file, self.log_path, self.on_stop = turn_file, record_file, log_path, on_stop
        self.max_tokens = max_tokens
        self.unproductive = 0
        self.pending_cut: Response | None = None  # a cut turn whose nudge is not yet in a request
        self.cut_nudges: list[str] = []  # the nudge standing in for each of Claude Code's continuation messages
        self.nudge_after: dict[str | None, str] = {}  # response id -> the nudge that followed it, in order
        self.lock = threading.Lock()
        self.turns = 0
        self.responses: list[Response] = []
        self.side_requests = 0
        self.upstream_errors: list[dict[str, Any]] = []
        self.request_settings: dict[str, Any] | None = None
        self.system_blocks: list[str] = []
        self.allowed_user_texts: set[str] = set()
        self.cli_messages: list[str] = []
        self.stripped: set[str] = set()
        self.stopped: tuple[str, str] | None = None
        self.connect = lambda: http.client.HTTPSConnection(UPSTREAM, timeout=900)  # a test swaps in a fake API
        mcp_env.write_json(turn_file, {"turn": 0})
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                proxy.handle(self)

            do_GET = do_POST

            def do_HEAD(self) -> None:  # Claude Code's connectivity check
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def allow_user_text(self, text: str) -> None:
        with self.lock:
            self.allowed_user_texts.add(text)

    def add_nudge(self, after: Response, text: str) -> None:
        """A nudge the runner sends after the unproductive turn `after` (Claude Code ended its run there)."""
        with self.lock:
            self.allowed_user_texts.add(text)
            self.nudge_after[after.id] = text

    def stop(self, cause: str, message: str) -> None:
        with self.lock:
            if self.stopped is not None:
                return
            self.stopped = (cause, message)
        self.on_stop(cause, message)

    def submitted(self) -> bool:
        try:
            return json.loads(self.record_file.read_text()).get("submission") is not None
        except (OSError, ValueError):
            return False

    def _refuse(self, h: BaseHTTPRequestHandler, message: str) -> None:
        body = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": message}}).encode()
        h.send_response(400)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(body)))
        h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.write(body)
        h.close_connection = True

    def _write_turn(self) -> None:
        mcp_env.write_json(self.turn_file, {"turn": self.turns})

    def handle(self, h: BaseHTTPRequestHandler) -> None:
        n = int(h.headers.get("content-length") or 0)
        raw = h.rfile.read(n) if n else b""
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        main = (
            h.command == "POST"
            and h.path.split("?")[0].endswith("/v1/messages")
            and is_main_request(body, self.system_prompt)
        )
        if main:
            body, stripped = sanitize_request(body)
            with self.lock:
                self.stripped.update(stripped)
        if main:
            if self.submitted():
                self.stop("submitted", "")
                return self._refuse(h, "wallfacer: the episode is over (submitted)")
            if self.unproductive > agent_io.MAX_UNPRODUCTIVE_TURNS:
                self.stop("unproductive_cap", "")
                return self._refuse(h, "wallfacer: the episode is over (unproductive turns)")
            if self.turns >= self.max_turns:
                self.stop("turn_limit", "")
                return self._refuse(h, "wallfacer: the episode is over (turn limit)")
            with self.lock:
                body, violation = self._replace_continuations(body)
                allowed = set(self.allowed_user_texts)
            if violation is None:
                violation, extra = guard_request(body, self.prompt, self.system_prompt, allowed)
            if violation:
                self.stop("guard", violation)
                return self._refuse(h, f"wallfacer guard: {violation}")
            cli_max_tokens = body.get("max_tokens")
            body = to_model_request(body, self.max_tokens)
            raw = json.dumps(body).encode()
            if self.request_settings is None:
                self.system_blocks = extra
                keep = ("model", "max_tokens", "temperature", "top_p", "top_k", "thinking", "output_config")
                self.request_settings = {k: body.get(k) for k in keep if k in body}
                self.request_settings["cli_max_tokens"] = cli_max_tokens
        else:
            self.side_requests += 1
        logged = body if main else {"model": (body or {}).get("model") if isinstance(body, dict) else None, "bytes": n}
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), "path": h.path, "main": main, "body": logged}) + "\n")
        self._forward(h, raw, main)

    def _replace_continuations(self, body: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        """After a turn cut at max_tokens Claude Code asks the model to resume with a message of its own; gate0 sends
        agent_io's length-cut nudge instead. Every such message in the history (any user text that is not ours) is
        replaced, in order, by the nudge chosen for its cut. A request after a cut that carries neither such a
        message nor a runner nudge (Claude Code retrying the cut turn) breaks parity: (body, violation)."""
        k = 0
        last_has_ours = False
        messages = []
        for i, m in enumerate(body.get("messages") or []):
            content = m.get("content")
            if i == 0 or m.get("role") != "user" or not isinstance(content, list):
                messages.append(m)
                continue
            new = []
            for b in content:
                if b.get("type") == "text" and b.get("text") not in self.allowed_user_texts:
                    if k == len(self.cut_nudges) and self.pending_cut is not None:
                        cut = self.pending_cut
                        nudge = agent_io.unproductive_turn_nudge(True, cut.cut_calls > 0, cut.thinking_chars > 0)
                        self.cut_nudges.append(nudge)
                        self.allowed_user_texts.add(nudge)
                        self.cli_messages.append(b.get("text", ""))
                        self.nudge_after[cut.id] = nudge
                        self.pending_cut = None
                    if k < len(self.cut_nudges):
                        b = {**b, "text": self.cut_nudges[k]}
                    k += 1
                elif b.get("type") == "text" and i == len(body["messages"]) - 1:
                    last_has_ours = True
                new.append(b)
            messages.append({**m, "content": new})
        if self.pending_cut is not None:
            if not last_has_ours:
                return (
                    body,
                    "a request after a length cut carries no continuation message (Claude Code retried the turn)",
                )
            self.pending_cut = None  # the runner's nudge, after Claude Code ended its run at the cut
        return {**body, "messages": messages}, None

    def _forward(self, h: BaseHTTPRequestHandler, raw: bytes, main: bool) -> None:
        conn = self.connect()
        drop = ("host", "connection", "accept-encoding", "content-length")  # the body may have been sanitized
        headers = {k: v for k, v in h.headers.items() if k.lower() not in drop}
        headers["Host"] = UPSTREAM
        headers["Accept-Encoding"] = "identity"
        try:
            conn.request(h.command, h.path, body=raw or None, headers=headers)
            resp = conn.getresponse()
        except OSError as e:
            self.upstream_errors.append({"status": None, "error": f"{type(e).__name__}: {e}"})
            h.send_error(502)
            return
        ok = resp.status == 200
        if not ok:
            payload = resp.read()
            text = payload[:1000].decode(errors="replace")
            self.upstream_errors.append({"status": resp.status, "error": text, "main": main})
            if resp.status == 429 or (main and RATE_LIMIT.search(text) and resp.status in (400, 403)):
                self.stop("rate_limit", f"HTTP {resp.status}: {text}")
            self._send(h, resp, [payload])
            return
        filt = ResponseFilter() if main else None
        if main:
            with self.lock:
                self.turns += 1
                self._write_turn()
        streamed = "text/event-stream" in (resp.getheader("content-type") or "")
        if filt is not None and not streamed:
            data = json.loads(resp.read())
            self._send(h, resp, [json.dumps(filt.whole(data)).encode()])
        else:
            self._send(h, resp, self._chunks(resp, filt))
        if filt is not None:
            with self.lock:
                if filt.response.complete:
                    self.responses.append(filt.response)
                    if filt.response.kind() in ("cut", "empty"):
                        self.unproductive += 1
                    if filt.response.cut:
                        self.pending_cut = filt.response
                else:  # a broken stream: Claude Code retries it as the same turn
                    self.turns -= 1
                    self._write_turn()

    @staticmethod
    def _chunks(resp, filt: ResponseFilter | None):
        while chunk := resp.read1(65536):
            yield filt.feed(chunk) if filt is not None else chunk
        if filt is not None and filt.buffer:
            yield filt.feed(b"\n\n")

    @staticmethod
    def _send(h: BaseHTTPRequestHandler, resp, chunks) -> None:
        h.send_response(resp.status)
        skip = ("transfer-encoding", "connection", "content-length", "content-encoding")
        for k, v in resp.getheaders():
            if k.lower() not in skip:
                h.send_header(k, v)
        h.send_header("Transfer-Encoding", "chunked")
        h.send_header("Connection", "close")
        h.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            for chunk in chunks:
                if chunk:
                    h.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    h.wfile.flush()
            h.wfile.write(b"0\r\n\r\n")
            h.wfile.flush()
        h.close_connection = True


# ------------------------------------------------------------------------------------------------------------------
# The stream-json output
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class StreamState:
    """What Claude Code's stream-json output says: the init event, the model's turns (by message id) and the tool
    results, and each run's result event."""

    init: dict[str, Any] | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)  # {id, model, text, thinking, calls: [...]}
    tool_results: dict[str, str] = field(default_factory=dict)
    # ("turn", message id) or ("result", tool_use_id), in stream order
    order: list[tuple[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    synthetic: list[str] = field(default_factory=list)  # Claude Code's own error messages in place of a model turn
    rate_limits: list[dict[str, Any]] = field(default_factory=list)  # rate_limit_event infos

    def feed(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            self.init = event
        elif kind == "assistant":
            msg = event.get("message") or {}
            if msg.get("model") == "<synthetic>":
                self.synthetic.append("".join(_texts(msg.get("content"))))
                return
            turn = next((t for t in self.turns if t["id"] == msg.get("id")), None)
            if turn is None:
                turn = {"id": msg.get("id"), "model": msg.get("model"), "text": "", "thinking": "", "calls": []}
                self.turns.append(turn)
                self.order.append(("turn", turn["id"]))
            for b in msg.get("content") or []:
                if b.get("type") == "text":
                    turn["text"] += b.get("text", "")
                elif b.get("type") == "thinking":
                    turn["thinking"] += b.get("thinking", "")
                elif b.get("type") == "tool_use":
                    turn["calls"].append({"id": b.get("id"), "name": b.get("name"), "input": b.get("input")})
        elif kind == "user":
            content = (event.get("message") or {}).get("content")
            for b in content if isinstance(content, list) else []:
                if b.get("type") == "tool_result":
                    self.tool_results[b.get("tool_use_id")] = _tool_result_text(b)
                    self.order.append(("result", b.get("tool_use_id")))
        elif kind == "result":
            self.results.append(event)
        elif kind == "rate_limit_event":
            self.rate_limits.append(event.get("rate_limit_info") or {})

    def last_turn_kind(self) -> str:
        """How the last model turn ended: "tool" (it made calls), "text" (text, no call) or "empty"."""
        if not self.turns:
            return "empty"
        turn = self.turns[-1]
        if turn["calls"]:
            return "tool"
        return "text" if turn["text"].strip() else "empty"

    def messages(self, prompt: str, nudge_after: dict[str | None, str]) -> list[dict[str, Any]]:
        """The conversation in gate0's record format (OpenAI style, the user's briefing first, tool names without
        Claude Code's prefix). Each nudge goes after the unproductive turn (by message id) that drew it."""
        out: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        names: dict[str, str] = {}
        turns = {t["id"]: t for t in self.turns}
        for kind, key in self.order:
            if kind == "turn":
                t = turns[key]
                msg: dict[str, Any] = {"role": "assistant", "content": t["text"]}
                if t["thinking"]:
                    msg["reasoning"] = t["thinking"]
                if t["calls"]:
                    msg["tool_calls"] = []
                    for c in t["calls"]:
                        name = str(c["name"]).removeprefix(TOOL_PREFIX)
                        names[c["id"]] = name
                        fn = {"name": name, "arguments": json.dumps(c["input"])}
                        msg["tool_calls"].append({"id": c["id"], "type": "function", "function": fn})
                out.append(msg)
                if key in nudge_after:
                    out.append({"role": "user", "content": nudge_after[key]})
            elif kind == "result":
                out.append({"role": "tool", "content": self.tool_results[key], "name": names.get(key, ""),
                            "tool_call_id": key})  # fmt: skip
        return out


def rate_limit_message(state: StreamState) -> str | None:
    """Claude Code's report of a rate or usage limit, if any."""
    for r in state.results:
        if r.get("api_error_status") == 429:
            return str(r.get("result") or "HTTP 429")
        if r.get("is_error") and RATE_LIMIT.search(str(r.get("result") or "")):
            return str(r.get("result"))
    for info in state.rate_limits:
        if info.get("status") not in (None, "allowed", "allowed_warning"):
            return f"rate_limit_event {json.dumps(info)}"
    for text in state.synthetic:
        if RATE_LIMIT.search(text):
            return text
    return None


def end_reason_of(
    state: StreamState,
    *,
    submitted: bool,
    stop: tuple[str, str] | None = None,
    unproductive: int = 0,
    last_kind: str | None = None,
    turns: int = 0,
    max_turns: int = agent_io.DEFAULT_MAX_TURNS,
    exit_error: str | None = None,
) -> tuple[str, str | None]:
    """(end_reason, error) of a finished episode, from the stream, the record's submission, the proxy's stop cause,
    its unproductive-turn count and its view of the last turn (`last_kind`, Response.kind; default: the stream's).
    Order: a broken guard, a submission, a rate limit, the unproductive cap, the turn limit, a CLI or API error,
    then how the last model turn ended."""
    cause, message = stop or (None, "")
    if cause == "guard":
        return "error", f"guard: {message}"
    if state.init is None and exit_error:
        return "error", exit_error
    if submitted:
        return "submitted", None
    limit = message if cause == "rate_limit" else rate_limit_message(state)
    if limit:
        return "error", f"rate limit: {limit}"
    login = next(
        (r.get("result") for r in state.results if r.get("is_error") and AUTH_FAILURE.search(str(r.get("result")))),
        None,
    )
    if login:
        return "error", f"login: {login}"
    if cause == "unproductive_cap":
        return "unproductive_cap", None
    if cause == "turn_limit" or any(r.get("subtype") == "error_max_turns" for r in state.results):
        return "turn_limit", None
    last = state.results[-1] if state.results else None
    if last is None:
        return "error", exit_error or "Claude Code ended without a result event"
    if last.get("is_error") or last.get("subtype") != "success":
        text = last.get("result") or "; ".join(state.synthetic) or last.get("subtype")
        return "error", f"claude code: {text}"
    kind = last_kind or state.last_turn_kind()
    if kind == "text":
        return "text_turn_end", None
    if kind in ("empty", "cut"):
        if unproductive > agent_io.MAX_UNPRODUCTIVE_TURNS:
            return "unproductive_cap", None
        if turns >= max_turns:
            return "turn_limit", None
    return "error", f"the run ended after a {kind} turn with no further turn"


# ------------------------------------------------------------------------------------------------------------------
# One episode
# ------------------------------------------------------------------------------------------------------------------
def child_env(proxy_url: str, max_tokens: int = MAX_TOKENS) -> dict[str, str]:
    """Claude Code's environment: this one without API keys, inherited Claude Code or OpenTelemetry settings, plus
    CHILD_ENV, the output cap (so Claude Code plans for the cap the proxy enforces) and the proxy as the API base
    URL."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k in KEEP_ENV or not (k.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "OTEL_")) or k == "CLAUDECODE")
    }
    return {**env, **CHILD_ENV, "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_tokens), "ANTHROPIC_BASE_URL": proxy_url}


def claude_command(claude: str, mcp_config: Path, model: str, max_turns: int, effort: str | None) -> list[str]:
    cmd = [
        claude, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--system-prompt", agent_io.system_prompt(max_turns), "--tools", "", "--strict-mcp-config",
        "--mcp-config", str(mcp_config), "--allowedTools", ",".join(EXPECTED_TOOLS), "--model", model,
        "--no-session-persistence", "--max-turns", str(max_turns), "--setting-sources", "",
        "--disable-slash-commands",
    ]  # fmt: skip
    return cmd + (["--effort", effort] if effort else [])


def mcp_config(data: Path, row: int, sample: int, record: Path, turn_file: Path, max_turns: int, backend: str) -> dict:
    args = ["-m", "wallfacer.mcp_env", "--data", str(data), "--row", str(row), "--sample", str(sample),
            "--out", str(record), "--turn-file", str(turn_file), "--max-turns", str(max_turns),
            "--python-backend", backend]  # fmt: skip
    env = {"PYTHONPATH": str(REPO), **{v: os.environ.get(v, "2") for v in gate0.THREAD_VARS}}
    return {
        "mcpServers": {mcp_env.SERVER_NAME: {"type": "stdio", "command": sys.executable, "args": args, "env": env}}
    }


def _user_line(text: str) -> bytes:
    return (json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n").encode()


async def _kill_group(proc: asyncio.subprocess.Process, grace: float = 10.0) -> None:
    """SIGTERM Claude Code's process group (the MCP server writes its record on SIGTERM), then SIGKILL stragglers."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.2)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        await proc.wait()


def _sum_usage(responses: list[Response]) -> tuple[int, int]:
    prompt = sum(
        r.usage.get("input_tokens", 0) + r.usage.get("cache_creation_input_tokens", 0)
        + r.usage.get("cache_read_input_tokens", 0)
        for r in responses
    )  # fmt: skip
    return prompt, sum(r.usage.get("output_tokens", 0) for r in responses)


async def run_episode(args: argparse.Namespace, row: dict[str, Any], sample: int, run_dir: Path,
                      harness: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """One sampled episode end to end; the merged record. Raises RunStopped, carrying the record, when a rate
    limit or a lost login ended it."""
    ep_dir = run_dir / f"{row['_index']}-{sample}"
    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    scratch = ep_dir / "cwd"
    scratch.mkdir(parents=True)
    record_file, turn_file = ep_dir / "record.json", ep_dir / "turn.json"
    config_file = ep_dir / "mcp.json"
    data = Path(args.data).resolve()
    cfg = mcp_config(data, row["_index"], sample, record_file, turn_file, args.max_turns, args.python_backend)
    config_file.write_text(json.dumps(cfg))
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    system_prompt = agent_io.system_prompt(args.max_turns)
    proxy = EpisodeProxy(row["prompt"], system_prompt, args.max_turns, turn_file, record_file,
                         ep_dir / "requests.jsonl", lambda cause, msg: loop.call_soon_threadsafe(stop_event.set),
                         max_tokens=args.max_tokens)  # fmt: skip
    state = StreamState()
    guard_error = exit_error = None
    start = time.monotonic()
    cmd = claude_command(args.claude, config_file, args.model, args.max_turns, args.effort)
    stderr_log = open(ep_dir / "stderr.txt", "wb")  # noqa: SIM115
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=scratch, env=child_env(proxy.url, args.max_tokens), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=stderr_log, start_new_session=True, limit=64 << 20,
    )  # fmt: skip
    proc.stdin.write(_user_line(row["prompt"]))
    await proc.stdin.drain()
    stream_log = open(ep_dir / "stream.jsonl", "w")  # noqa: SIM115
    deadline = start + args.episode_timeout
    try:
        while True:
            line_task = asyncio.ensure_future(proc.stdout.readline())
            stop_task = asyncio.ensure_future(stop_event.wait())
            done, _ = await asyncio.wait(
                {line_task, stop_task}, timeout=max(0.0, deadline - time.monotonic()),
                return_when=asyncio.FIRST_COMPLETED,
            )  # fmt: skip
            if line_task not in done:
                line_task.cancel()
                stop_task.cancel()
                if not done:
                    exit_error = f"episode timeout after {args.episode_timeout:g}s"
                break
            stop_task.cancel()
            line = line_task.result()
            if not line:
                code = await proc.wait()
                if code:
                    exit_error = f"claude exited with code {code}: {(ep_dir / 'stderr.txt').read_text()[-1000:]}"
                break
            stream_log.write(line.decode(errors="replace"))
            stream_log.flush()
            try:
                event = json.loads(line)
            except ValueError:
                continue
            state.feed(event)
            if event.get("type") == "system" and event.get("subtype") == "init":
                guard_error = guard_init(event, scratch)
                if guard_error:
                    break
            if event.get("type") != "result":
                continue
            # One run of Claude Code is over: a nudge after an unproductive turn, else the episode is over.
            if proxy.submitted() or event.get("is_error") or event.get("subtype") != "success":
                break
            last = proxy.responses[-1] if proxy.responses else Response()
            if last.kind() not in ("cut", "empty"):
                break
            if proxy.unproductive > agent_io.MAX_UNPRODUCTIVE_TURNS or proxy.turns >= args.max_turns:
                break
            nudge = agent_io.unproductive_turn_nudge(
                last.cut, bool(last.tool_calls or last.dropped_calls or last.cut_calls), last.thinking_chars > 0
            )
            proxy.add_nudge(last, nudge)
            proc.stdin.write(_user_line(nudge))
            await proc.stdin.drain()
    finally:
        with contextlib.suppress(Exception):
            proc.stdin.close()
        await _kill_group(proc)
        stream_log.close()
        stderr_log.close()
        proxy.close()
    wall_s = time.monotonic() - start
    if not record_file.exists():  # the server never started: score the untouched episode
        episode = Episode(LabSpec.from_json(row["answer"]))
        rec = mcp_env.build_record(row, sample, episode, end_reason="error", error=None, turns=0, tool_calls=0,
                                   wall_s=wall_s, date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                   messages=[])  # fmt: skip
    else:
        rec = json.loads(record_file.read_text())
    stop = ("guard", guard_error) if guard_error else proxy.stopped
    if rec.get("agent_io_blob") != mcp_env.AGENT_IO_BLOB:
        changed = f"server {rec.get('agent_io_blob')}, runner {mcp_env.AGENT_IO_BLOB}"
        stop = ("guard", f"agent_io.py changed during the run ({changed})")
    last_kind = proxy.responses[-1].kind() if proxy.responses else None
    end_reason, error = end_reason_of(
        state, submitted=rec.get("submission") is not None, stop=stop, unproductive=proxy.unproductive,
        last_kind=last_kind, turns=proxy.turns, max_turns=args.max_turns, exit_error=exit_error,
    )  # fmt: skip
    prompt_tokens, completion_tokens = _sum_usage(proxy.responses)
    results = [{k: r.get(k) for k in ("subtype", "is_error", "num_turns", "total_cost_usd", "usage",
                                      "api_error_status", "terminal_reason")} for r in state.results]  # fmt: skip
    init = state.init or {}
    rec.update(
        {
            "model": f"claude-code/{init.get('model') or args.model}",
            "end_reason": end_reason,
            "error": error,
            "turns": proxy.turns,
            "text_turns": int(end_reason == "text_turn_end"),
            "unproductive_turns": proxy.unproductive,
            "wall_s": round(wall_s, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_chars": sum(r.thinking_chars for r in proxy.responses),
            "finish_length": sum(r.stop_reason == "max_tokens" for r in proxy.responses),
            "dropped_calls": sum(r.dropped_calls for r in proxy.responses),
            "tool_name_artifacts": rec.get("tool_name_artifacts", 0) + sum(r.name_artifacts for r in proxy.responses),
            "usd": None,  # nothing is billed per token on the subscription; see usd_notional
            "usd_notional": max((r.get("total_cost_usd") or 0.0 for r in state.results), default=None),
            "served_model": sorted({r.model for r in proxy.responses if r.model}),
            **harness,
            "temperature": (proxy.request_settings or {}).get("temperature"),
            "harness": {
                "name": "claude-code",
                "cli_version": init.get("claude_code_version"),
                "agent_io_blob": mcp_env.AGENT_IO_BLOB,
                "model": init.get("model"),
                "requested_model": args.model,
                "effort": args.effort,
                "max_tokens": args.max_tokens,
                "request": proxy.request_settings,
                "system_blocks": proxy.system_blocks,
                "cli_messages": proxy.cli_messages,
                "stripped": sorted(proxy.stripped),
                "rate_limit": state.rate_limits[-1] if state.rate_limits else None,
                "side_requests": proxy.side_requests,
                "upstream_errors": proxy.upstream_errors[:5],
                "results": results,
                "nudges": len(proxy.nudge_after),
                "cut_calls": sum(r.cut_calls for r in proxy.responses),
            },
            "messages": state.messages(row["prompt"], proxy.nudge_after),
        }
    )
    if error and error.startswith(FATAL_ERRORS):
        raise RunStopped(rec)
    return rec


# ------------------------------------------------------------------------------------------------------------------
# The run
# ------------------------------------------------------------------------------------------------------------------
def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Claude Code --model: an alias (haiku, sonnet, opus, fable) or id.")
    p.add_argument("--data", default=str(DEFAULT_DATA), help="Episode rows (.jsonl); dev rows only.")
    p.add_argument("--split", default="dev", choices=("dev",), help="Closed models run on dev only.")
    p.add_argument("--n", type=int, default=100, help="Episodes (N rows from --start).")
    p.add_argument("--start", type=int, default=0, help="The first row.")
    p.add_argument("--samples", type=int, default=1, help="Samples per episode.")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=agent_io.DEFAULT_MAX_TURNS)
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="Output tokens per turn, as gate0's flag.")
    p.add_argument(
        "--effort", default=None, help="Claude Code --effort (low, medium, high, xhigh, max); default: its own."
    )
    p.add_argument("--python-backend", choices=("docker", "modal", "local"), default="docker")
    p.add_argument("--episode-timeout", type=float, default=EPISODE_TIMEOUT_S, help="Wall seconds per episode.")
    p.add_argument("--claude", default=shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude"))
    p.add_argument("--out", default=None, help=f"JSONL of records, under {CLOSED_DIR} (default: named by model).")
    args = p.parse_args(argv)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    args.out = Path(args.out or CLOSED_DIR / f"claude-code_{safe}_{args.split}.jsonl").expanduser().resolve()
    if CLOSED_DIR.resolve() not in args.out.parents:
        p.error(f"--out must lie under {CLOSED_DIR}: closed-model records are eval only")
    if importlib.util.find_spec("mcp") is None:
        p.error("the MCP SDK is missing: run under `uv run --no-project --with mcp==2.3.0 ...` (see the docstring)")
    return args


def _load_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    with open(args.data) as f:
        rows = [json.loads(line) for line in f if line.strip()][args.start : args.start + args.n]
    wrong = sorted({str(r.get("split")) for r in rows} - {args.split})
    if wrong:
        raise SystemExit(f"{args.data} holds {wrong} rows: closed models run on {args.split} only")
    return [{**row, "_index": args.start + i} for i, row in enumerate(rows)]


async def _run(args: argparse.Namespace, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
    run_dir = RUNS_DIR / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}"
    run_dir.mkdir(parents=True)
    harness = {"git_commit": gate0.git_commit(), "data_sha256": gate0.data_sha256(args, rows),
               "reasoning_effort": args.effort, "extra_body": None}  # fmt: skip
    total = len(rows) * args.samples
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": f"claude-code/{args.model}", "total": total, "started": time.time(), "pid": os.getpid(),
            "base_url": "claude-code", "split": args.split, "data": args.data, "run_dir": str(run_dir)}  # fmt: skip
    Path(f"{args.out}.meta.json").write_text(json.dumps(meta))
    sem = asyncio.Semaphore(args.concurrency)
    task = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # cancel, so every episode stops its Claude Code
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    results: list[dict[str, Any]] = []
    stopped: str | None = None
    with open(args.out, "a") as out:

        async def one(row: dict[str, Any], sample: int) -> None:
            nonlocal stopped
            async with sem:
                if stopped:
                    return
                try:
                    rec = await run_episode(args, row, sample, run_dir, harness)
                except RunStopped as e:
                    rec = e.args[0]
                    stopped = stopped or rec["error"]
                out.write(json.dumps(rec) + "\n")
                out.flush()
                results.append(rec)
                logger.info(
                    "row %s sample %d: %s, %d turns, %d+%d tokens, %.0fs%s", row["_index"], sample, rec["end_reason"],
                    rec["turns"], rec["prompt_tokens"], rec["completion_tokens"], rec["wall_s"],
                    f" ({rec['error']})" if rec["error"] else "",
                )  # fmt: skip

        await asyncio.gather(*(one(row, s) for row in rows for s in range(args.samples)))
    return results, stopped


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _parse(argv)
    rows = _load_rows(args)
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        if os.environ.get(var):
            logger.warning(
                "%s is set here; it is removed from Claude Code's environment (the subscription is used)", var
            )
    try:
        results, stopped = asyncio.run(_run(args, rows))
    except asyncio.CancelledError:
        raise SystemExit("interrupted: the running episodes were stopped and not recorded") from None
    summary = gate0.summarise(results, args.split, args.samples)
    summary.update(
        {"success_threshold": SUCCESS_THRESHOLD, "model": f"claude-code/{args.model}", "out": str(args.out)}
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    if stopped:
        sys.stderr.write(f"stopped, no new episodes started: {stopped}\n")
        raise SystemExit(2)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
