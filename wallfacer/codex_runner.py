"""Wallfacer episodes played by OpenAI models through the Codex CLI (`codex exec`), on the logged-in ChatGPT
subscription, for the leaderboard. Closed-model records are eval only: they go under CLOSED_DIR and nowhere else.

The sibling of claude_runner.py, with the same tools (wallfacer/mcp_env.py, one stdio MCP server per episode, so
every tool reply is gate0's text byte for byte), the same record schema and the same scoring path. Codex CLI talks
to the ChatGPT Codex backend through a model provider whose base URL is a local proxy (requires_openai_auth, so the
CLI's ChatGPT login authenticates every request and no API key is used). The proxy owns what the model sees:
- The request. Every request is rebuilt from Codex's: agent_io's system prompt as the one developer message, our
  three tools (agent_io.tools(sandbox=True): names, descriptions and schemas) as the only tools, the briefing as the
  first user message, then the conversation. Codex's own developer messages (base instructions, skills, multi-agent
  notes), its environment_context message and its tool list are dropped; their headings go to harness.stripped. Any
  other user text, or a briefing that is not the row's, breaks the guard (error).
- Tool names. Codex exposes the MCP tools in the namespace mcp__wallfacer; the model sees them as plain functions,
  and the proxy puts the namespace back on the model's calls (after agent_io's normalize_tool_name, counted in
  tool_name_artifacts) and strips it from the history.
- Turns. One turn is one model response, as in gate0; the proxy counts them, writes the current turn for the MCP
  server's turns note, and refuses a 13th request (turn_limit).
- Output tokens. max_output_tokens is min(--max-tokens, what is left of --max-episode-tokens) on every request
  (reasoning included, as the API counts it); the request after the budget leaves less than --answer-tokens is
  refused (output_budget), as eval.py.
- The per-turn call cap and length cuts. The proxy reads the whole response before Codex sees it. A turn cut at
  max_output_tokens or with neither text nor calls is unproductive: Codex never sees it; the proxy keeps the cut
  turn's text, adds agent_io's nudge as a user message, asks the model again (a new turn), and keeps both in every
  later request at the same place, as gate0's history has them. The turn after the last allowed unproductive one is
  refused (unproductive_cap). Calls after the 5th in a turn are dropped (neither run nor answered).
- A submission ends the episode: the request after it is refused and the runner stops Codex.
- A text reply (no calls) is the final answer (text_turn_end): Codex ends its run there.
The gaps that remain:
- Temperature. The backend refuses a temperature parameter ("Unsupported parameter"); none is sent, so sampling is
  the model's default. Reasoning effort and text verbosity are what Codex sends (the CLI's default for the model,
  or --effort), recorded under harness.request.
- Reasoning. The model's reasoning comes back encrypted (store false) and goes back in the history as Codex sends
  it; reasoning_chars is 0 and the reasoning token count is under harness.reasoning_tokens.
- Unknown tool names and malformed arguments are answered by Codex, not by EpisodeTools.
- API errors. Codex retries a failed request itself. An episode that ends in an error is rerun as a new episode up to
  3 times (gate0.MAX_EPISODE_RETRIES); a usage limit (HTTP 429) or a window at --stop-usage ends the run (exit code
  2) and a rerun of the same command resumes.

Isolation. Each episode runs Codex in a fresh empty working directory with --ephemeral, --ignore-user-config,
--ignore-rules and every optional feature that adds tools or hooks disabled, only the wallfacer MCP server
configured, and OPENAI_API_KEY, CODEX_API_KEY and OPENAI_BASE_URL removed from its environment. Whatever Codex still
adds never reaches the model (see "The request").

    uv run --no-project --with mcp==2.3.0 --with openai --with numpy --with scipy --with sympy --with scikit-learn \\
        python -m wallfacer.codex_runner --model gpt-6.2-sol --split dev --n 2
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
from wallfacer.claude_runner import (
    ANSWER_TOKENS,
    CLOSED_DIR,
    DATA_DIR,
    EPISODE_TIMEOUT_S,
    EPISODE_TOKENS,
    MAX_TOKENS,
    RunStopped,
    _kill_group,
    _load_rows,
    read_records,
)
from wallfacer.core.episode import Episode
from wallfacer.core.types import LabSpec

logger = logging.getLogger("wallfacer.codex_runner")

REPO = Path(__file__).resolve().parents[1]
RUNS_DIR = Path.home() / ".cache" / "wallfacer" / "codex-runs"
UPSTREAM = "chatgpt.com"
UPSTREAM_PREFIX = "/backend-api/codex"
UPSTREAM_IDLE_S = 180  # a stalled response stream is dropped (502) and Codex retries the turn
NAMESPACE = f"mcp__{mcp_env.SERVER_NAME}"
# Codex's compact request format; it forbids parallel tool calls, so the proxy sends the standard format instead.
LITE_HEADER = "x-openai-internal-codex-responses-lite"
TOOL_NAMES = tuple(t["name"] for t in mcp_env.mcp_tools())
FATAL_ERRORS = ("rate limit: ", "login: ")
# Codex features that add tools, hooks or instructions; all off. The proxy drops whatever is left anyway.
DISABLED_FEATURES = (
    "code_mode", "code_mode_only", "code_mode_host", "multi_agent", "multi_agent_v2", "apps", "plugins", "hooks",
    "image_generation", "shell_tool", "browser_use", "computer_use", "in_app_browser", "goals", "sleep_tool",
    "tool_suggest", "skill_search", "shell_snapshot", "remote_plugin", "skill_mcp_dependency_install",
    "mcp_lazy_stdio_startup", "deferred_tool_world_state", "incremental_tools", "incremental_tools_legacy",
)  # fmt: skip
DROP_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL")


def model_tools() -> list[dict[str, Any]]:
    """Our tools in the Responses format (the request's top-level tools)."""
    tools = [
        {"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
         "strict": False, "parameters": t["function"]["parameters"]}
        for t in agent_io.tools(True)
    ]  # fmt: skip
    return tools


def _text_of(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content or [] if isinstance(c, dict))


def _heading(text: str) -> str:
    return text.strip().splitlines()[0][:80] if text.strip() else ""


def _user(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


@dataclass
class Response:
    """One model response as the proxy relayed it (after gate0's per-turn rules)."""

    id: str | None = None
    model: str | None = None
    status: str | None = None
    text: str = ""
    tool_calls: list[str] = field(default_factory=list)
    dropped_calls: int = 0
    cut_calls: int = 0
    name_artifacts: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    output: list[dict[str, Any]] = field(default_factory=list)  # the items Codex got (or the kept text of a cut)

    @property
    def cut(self) -> bool:
        return self.status == "incomplete"

    def kind(self) -> str:
        if self.cut:
            return "cut"
        if self.tool_calls:
            return "tool"
        return "text" if self.text.strip() else "empty"


def parse_sse(raw: bytes) -> list[dict[str, Any]]:
    events = []
    for block in raw.replace(b"\r\n", b"\n").split(b"\n\n"):
        lines = [line[5:].lstrip() for line in block.split(b"\n") if line.startswith(b"data:")]
        if not lines:
            continue
        with contextlib.suppress(ValueError):
            data = json.loads(b"\n".join(lines))
            if isinstance(data, dict):
                events.append(data)
    return events


def filter_response(events: list[dict[str, Any]], max_calls: int) -> tuple[Response, list[dict[str, Any]]]:
    """The Response summary and the events Codex gets: calls after the first `max_calls` dropped (all of them in a
    cut turn), kept calls renamed into Codex's MCP namespace, output indexes renumbered."""
    final = next((e["response"] for e in reversed(events) if e.get("type") in
                  ("response.completed", "response.incomplete", "response.failed")), None) or {}  # fmt: skip
    r = Response(id=final.get("id"), model=final.get("model"), status=final.get("status"),
                 usage=final.get("usage") or {})  # fmt: skip
    output = final.get("output") or []
    dropped_ids: set[str] = set()
    dropped_idx: set[int] = set()
    kept_calls = 0
    for i, item in enumerate(output):
        if item.get("type") == "message" and item.get("role") == "assistant":
            r.text += _text_of(item)
        if item.get("type") not in ("function_call", "custom_tool_call"):
            continue
        if r.cut:
            r.cut_calls += 1
        elif kept_calls >= max_calls:
            r.dropped_calls += 1
        else:
            kept_calls += 1
            name = agent_io.normalize_tool_name(str(item.get("name", "")))
            r.tool_calls.append(name)
            r.name_artifacts += name != item.get("name")
            continue
        dropped_ids.add(item.get("id"))
        dropped_idx.add(i)

    def fix(item: dict[str, Any]) -> dict[str, Any]:
        if item.get("type") == "function_call":
            name = agent_io.normalize_tool_name(str(item.get("name", "")))
            if name in TOOL_NAMES:
                return {**item, "name": name, "namespace": NAMESPACE}
        return item

    def index(i: int) -> int:
        return i - sum(1 for d in dropped_idx if d < i)

    r.output = [fix(it) for i, it in enumerate(output) if i not in dropped_idx]
    out = []
    for e in events:
        item = e.get("item")
        if (isinstance(item, dict) and item.get("id") in dropped_ids) or e.get("item_id") in dropped_ids:
            continue
        if isinstance(e.get("output_index"), int) and e["output_index"] in dropped_idx:
            continue
        e = dict(e)
        if isinstance(item, dict):
            e["item"] = fix(item)
        if isinstance(e.get("output_index"), int):
            e["output_index"] = index(e["output_index"])
        if isinstance(e.get("response"), dict) and e.get("type") in ("response.completed", "response.incomplete"):
            e["response"] = {**e["response"], "output": r.output}
        out.append(e)
    return r, out


def to_sse(events: list[dict[str, Any]]) -> bytes:
    return b"".join(f"event: {e.get('type')}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


class EpisodeProxy:
    """A local HTTP proxy to the ChatGPT Codex backend for one episode (Codex reaches it as its model provider's
    base URL). Logs every model request body as sent (never a header) to `log_path`, writes the turn count to
    `turn_file`, and calls `on_stop(cause, message)` once when the episode must end: "submitted",
    "unproductive_cap", "turn_limit", "output_budget", "guard" or "rate_limit"."""

    def __init__(self, prompt: str, system_prompt: str, max_turns: int, turn_file: Path, record_file: Path,
                 log_path: Path, on_stop, max_tokens: int = MAX_TOKENS, episode_tokens: int | None = None,
                 answer_tokens: int = ANSWER_TOKENS):  # fmt: skip
        self.prompt, self.system_prompt, self.max_turns = prompt, system_prompt, max_turns
        self.turn_file, self.record_file, self.log_path, self.on_stop = turn_file, record_file, log_path, on_stop
        self.max_tokens, self.episode_tokens, self.answer_tokens = max_tokens, episode_tokens, answer_tokens
        self.generated = 0
        self.unproductive = 0
        self.turns = 0
        self.responses: list[Response] = []
        self.insertions: dict[int, list[dict[str, Any]]] = {}  # Codex input length -> items the proxy added there
        self.nudges: list[tuple[str | None, str]] = []  # (the unproductive response's id, the nudge after it)
        self.last_input: list[dict[str, Any]] = []
        self.rate_headers: dict[str, str] = {}
        self.request_settings: dict[str, Any] | None = None
        self.stripped: set[str] = set()
        self.side_requests = 0
        self.upstream_errors: list[dict[str, Any]] = []
        self.stopped: tuple[str, str] | None = None
        self.lock = threading.Lock()
        self.connect = lambda: http.client.HTTPSConnection(UPSTREAM, timeout=UPSTREAM_IDLE_S)
        mcp_env.write_json(turn_file, {"turn": 0})
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                proxy.handle(self)

            do_GET = do_POST

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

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

    # -- requests --------------------------------------------------------------------------------------------------
    def rebuild_input(self, raw_input: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
        """Codex's input as the model sees it: (items, guard violation or None)."""
        items: list[dict[str, Any]] = [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": self.system_prompt}]}
        ]
        seen_prompt = False
        for i, item in enumerate([*raw_input, None]):
            items.extend(self.insertions.get(i, []))
            if item is None:
                break
            kind, role = item.get("type"), item.get("role")
            if kind == "additional_tools":
                names = [
                    f"{ns.get('name')}.{t.get('name')}"
                    for ns in item.get("tools") or []
                    for t in ns.get("tools") or [ns]
                ]
                self.stripped.add("tools: " + ",".join(sorted(names))[:300])
                continue
            if kind == "message" and role in ("developer", "system"):
                self.stripped.add(f"{role}: {_heading(_text_of(item))}")
                continue
            if kind == "message" and role == "user":
                text = _text_of(item)
                if text.lstrip().startswith("<environment_context>"):
                    self.stripped.add("user: <environment_context>")
                    continue
                if text.strip() == self.prompt.strip() and not seen_prompt:
                    seen_prompt = True
                    items.append(_user(self.prompt))
                    continue
                return items, f"user text that is not the briefing: {_heading(text)!r}"
            if kind == "function_call" and item.get("namespace") == NAMESPACE:
                item = {k: v for k, v in item.items() if k != "namespace"}
            elif kind in ("tool_search_call", "tool_search_output"):
                return items, f"Codex sent a {kind} item"
            items.append(item)
        if not seen_prompt:
            return items, "the request carries no briefing"
        return items, None

    def handle(self, h: BaseHTTPRequestHandler) -> None:
        n = int(h.headers.get("content-length") or 0)
        raw = h.rfile.read(n) if n else b""
        path = h.path.split("?")[0]
        if h.command == "GET" and path == "/models":
            return self._models(h)
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        if h.command != "POST" or path != "/responses" or not isinstance(body, dict):
            self.side_requests += 1
            return self._refuse(h, f"wallfacer: {h.command} {path} is not forwarded")
        raw_input = body.get("input") or []
        with self.lock:
            if self.stopped is not None:
                return self._refuse(h, f"wallfacer: the episode is over ({self.stopped[0]})")
            items, violation = self.rebuild_input(raw_input)
        if violation:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "refused": violation, "body": body}) + "\n")
            self.stop("guard", violation)
            return self._refuse(h, f"wallfacer guard: {violation}")
        while True:
            cause = self._limit()
            if cause:
                self.stop(cause, "")
                return self._refuse(h, f"wallfacer: the episode is over ({cause})")
            cap = self.max_tokens
            if self.episode_tokens is not None:
                cap = min(cap, self.episode_tokens - self.generated)
            req = {k: v for k, v in body.items() if k not in ("tools", "instructions", "temperature")}
            req.update(
                {
                    "input": items,
                    "tools": model_tools(),
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "max_output_tokens": cap,
                }
            )
            if self.request_settings is None:
                keep = ("model", "reasoning", "text", "parallel_tool_calls", "store", "include", "service_tier")
                self.request_settings = {k: req.get(k) for k in keep if k in req}
                self.request_settings["max_output_tokens"] = self.max_tokens
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "body": req}) + "\n")
            status, headers, payload = self._upstream(h, json.dumps(req).encode())
            if status != 200:
                return self._send(h, status, headers, payload)
            events = parse_sse(payload)
            response, out = filter_response(events, agent_io.MAX_TOOL_CALLS_PER_TURN)
            with self.lock:
                self.turns += 1
                mcp_env.write_json(self.turn_file, {"turn": self.turns})
                self.responses.append(response)
                self.generated += int(response.usage.get("output_tokens") or 0)
                self.last_input = items + response.output
            if response.kind() not in ("cut", "empty"):
                return self._send(h, 200, headers, to_sse(out))
            # Unproductive: Codex never sees it. Keep the cut turn's text, nudge, ask again.
            self.unproductive += 1
            kept = [it for it in response.output if it.get("type") == "message" and _text_of(it).strip()]
            nudge = agent_io.unproductive_turn_nudge(
                response.cut,
                response.cut_calls > 0,
                bool((response.usage.get("output_tokens_details") or {}).get("reasoning_tokens")),  # fmt: skip
            )
            added = [*kept, _user(nudge)]
            self.insertions.setdefault(len(raw_input), []).extend(added)
            self.nudges.append((response.id, nudge))
            items = items + added

    def _limit(self) -> str | None:
        if self.submitted():
            return "submitted"
        if self.unproductive > agent_io.MAX_UNPRODUCTIVE_TURNS:
            return "unproductive_cap"
        if self.turns >= self.max_turns:
            return "turn_limit"
        if self.episode_tokens is not None and self.episode_tokens - self.generated < self.answer_tokens:
            return "output_budget"
        return None

    # -- the wire --------------------------------------------------------------------------------------------------
    def _headers(self, h: BaseHTTPRequestHandler) -> dict[str, str]:
        drop = ("host", "connection", "accept-encoding", "content-length", LITE_HEADER)
        headers = {k: v for k, v in h.headers.items() if k.lower() not in drop}
        return {**headers, "Host": UPSTREAM, "Accept-Encoding": "identity"}

    def _upstream(self, h: BaseHTTPRequestHandler, raw: bytes) -> tuple[int, list[tuple[str, str]], bytes]:
        conn = self.connect()
        try:
            conn.request("POST", UPSTREAM_PREFIX + "/responses", body=raw, headers=self._headers(h))
            resp = conn.getresponse()
            payload = resp.read() if resp.status != 200 else self._read_stream(resp)
        except OSError as e:  # timeouts included: Codex retries the turn
            self.upstream_errors.append({"status": None, "error": f"{type(e).__name__}: {e}"})
            return 502, [], json.dumps({"detail": f"wallfacer proxy: {e}"}).encode()
        finally:
            conn.close()
        limits = {k.lower(): v for k, v in resp.getheaders() if k.lower().startswith("x-codex-")
                  and "turn-state" not in k.lower()}  # fmt: skip
        if limits:
            self.rate_headers = limits
        if resp.status != 200:
            text = payload[:1000].decode(errors="replace")
            self.upstream_errors.append({"status": resp.status, "error": text})
            if resp.status == 429 or re.search(r"usage limit|rate limit", text, re.I):
                self.stop("rate_limit", f"HTTP {resp.status}: {text}")
        return resp.status, resp.getheaders(), payload

    @staticmethod
    def _read_stream(resp) -> bytes:
        """The SSE body up to its terminal event (the stream may stay open after it)."""
        buf = b""
        while chunk := resp.read1(65536):
            buf += chunk
            if re.search(
                rb"event: response\.(completed|incomplete|failed)\b|\"type\": ?\"response\.(completed|incomplete|failed)\"",
                buf,
            ):
                tail = buf.replace(b"\r\n", b"\n")
                last = max(tail.rfind(b"response.completed"), tail.rfind(b"response.incomplete"),
                           tail.rfind(b"response.failed"))  # fmt: skip
                if b"\n\n" in tail[last:]:
                    return buf
        raise OSError(f"the stream ended before its terminal event ({len(buf)} bytes)")

    def _models(self, h: BaseHTTPRequestHandler) -> None:
        """Codex's model list, with tool_mode cleared so Codex calls MCP tools directly (not through code mode)."""
        conn = self.connect()
        try:
            conn.request("GET", UPSTREAM_PREFIX + h.path, headers=self._headers(h))
            resp = conn.getresponse()
            payload = resp.read()
        except OSError as e:
            return self._send(h, 502, [], json.dumps({"detail": str(e)}).encode())
        if resp.status == 200:
            with contextlib.suppress(ValueError):
                data = json.loads(payload)
                for m in data.get("models") or []:
                    m["tool_mode"] = None
                payload = json.dumps(data).encode()
        self._send(h, resp.status, resp.getheaders(), payload)

    def _refuse(self, h: BaseHTTPRequestHandler, message: str) -> None:
        self._send(h, 400, [("Content-Type", "application/json")], json.dumps({"detail": message}).encode())

    @staticmethod
    def _send(h: BaseHTTPRequestHandler, status: int, headers, payload: bytes) -> None:
        h.send_response(status)
        skip = ("transfer-encoding", "connection", "content-length", "content-encoding")
        for k, v in headers:
            if k.lower() not in skip:
                h.send_header(k, v)
        h.send_header("Content-Length", str(len(payload)))
        h.send_header("Connection", "close")
        h.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            h.wfile.write(payload)
            h.wfile.flush()
        h.close_connection = True

    # -- the record ------------------------------------------------------------------------------------------------
    def messages(self) -> list[dict[str, Any]]:
        """The conversation in gate0's record format, from the last request and its response."""
        out: list[dict[str, Any]] = []
        names: dict[str, str] = {}
        for item in self.last_input:
            kind, role = item.get("type"), item.get("role")
            if kind == "message" and role == "user":
                out.append({"role": "user", "content": _text_of(item)})
            elif kind == "message" and role == "assistant":
                out.append({"role": "assistant", "content": _text_of(item)})
            elif kind == "function_call":
                if not out or out[-1]["role"] != "assistant" or out[-1].get("_closed"):
                    out.append({"role": "assistant", "content": ""})
                call_id = item.get("call_id")
                name = agent_io.normalize_tool_name(str(item.get("name", "")))
                names[call_id] = name
                fn = {"name": name, "arguments": item.get("arguments") or "{}"}
                out[-1].setdefault("tool_calls", []).append({"id": call_id, "type": "function", "function": fn})
            elif kind == "function_call_output":
                if out and out[-1]["role"] == "assistant":
                    out[-1]["_closed"] = True
                output = item.get("output")
                text = output if isinstance(output, str) else _text_of({"content": output})
                out.append({"role": "tool", "content": text, "name": names.get(item.get("call_id"), ""),
                            "tool_call_id": item.get("call_id")})  # fmt: skip
        for m in out:
            m.pop("_closed", None)
        return out


def codex_command(codex: str, model: str, proxy_url: str, system_file: Path, server: dict[str, Any],
                  effort: str | None) -> list[str]:  # fmt: skip
    provider = (f'{{name="wallfacer-proxy", base_url={json.dumps(proxy_url)}, wire_api="responses", '
                f"requires_openai_auth=true}}")  # fmt: skip
    mcp = (f"{{command={json.dumps(server['command'])}, args={json.dumps(server['args'])}, "
           f"env={{{', '.join(f'{k}={json.dumps(v)}' for k, v in server['env'].items())}}}, "
           f'default_tools_approval_mode="approve", required=true, startup_timeout_sec=60}}')  # fmt: skip
    cmd = [codex, "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--ignore-rules",
           "-m", model, "-s", "read-only", "-c", "model_provider=wallfacer-proxy",
           "-c", f"model_providers.wallfacer-proxy={provider}", "-c", f"model_instructions_file={json.dumps(str(system_file))}",
           "-c", 'web_search="disabled"', "-c", f"mcp_servers.{mcp_env.SERVER_NAME}={mcp}"]  # fmt: skip
    for feat in DISABLED_FEATURES:
        cmd += ["--disable", feat]
    if effort:
        cmd += ["-c", f"model_reasoning_effort={json.dumps(effort)}"]
    return [*cmd, "-"]


def mcp_server(data: Path, row: int, sample: int, record: Path, turn_file: Path, max_turns: int, backend: str) -> dict:
    args = ["-m", "wallfacer.mcp_env", "--data", str(data), "--row", str(row), "--sample", str(sample),
            "--out", str(record), "--turn-file", str(turn_file), "--max-turns", str(max_turns),
            "--python-backend", backend]  # fmt: skip
    env = {"PYTHONPATH": str(REPO), **{v: os.environ.get(v, "1") for v in gate0.THREAD_VARS}}
    return {"command": sys.executable, "args": args, "env": env}


def end_reason_of(stop: tuple[str, str] | None, *, submitted: bool, last_kind: str | None,
                  exit_error: str | None) -> tuple[str, str | None]:  # fmt: skip
    cause, message = stop or (None, "")
    if cause == "guard":
        return "error", f"guard: {message}"
    if submitted:
        return "submitted", None
    if cause == "rate_limit":
        return "error", f"rate limit: {message}"
    if cause in ("unproductive_cap", "turn_limit", "output_budget"):
        return cause, None
    if exit_error:
        if re.search(r"401|unauthori[sz]ed|log ?in", exit_error, re.I):
            return "error", f"login: {exit_error}"
        return "error", exit_error
    if last_kind == "text":
        return "text_turn_end", None
    return "error", f"codex ended after a {last_kind} turn with no further turn"


async def run_episode(args: argparse.Namespace, row: dict[str, Any], sample: int, run_dir: Path,
                      harness: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    ep_dir = run_dir / f"{row['_index']}-{sample}"
    attempt = 1
    while ep_dir.exists():
        ep_dir = run_dir / f"{row['_index']}-{sample}-a{attempt}"
        attempt += 1
    scratch = ep_dir / "cwd"
    scratch.mkdir(parents=True)
    record_file, turn_file, system_file = ep_dir / "record.json", ep_dir / "turn.json", ep_dir / "system.txt"
    system_prompt = agent_io.system_prompt(args.max_turns)
    system_file.write_text(system_prompt)
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    proxy = EpisodeProxy(row["prompt"], system_prompt, args.max_turns, turn_file, record_file,
                         ep_dir / "requests.jsonl", lambda cause, msg: loop.call_soon_threadsafe(stop_event.set),
                         max_tokens=args.max_tokens, episode_tokens=args.max_episode_tokens or None,
                         answer_tokens=args.answer_tokens)  # fmt: skip
    server = mcp_server(Path(args.data), row["_index"], sample, record_file, turn_file, args.max_turns,
                        args.python_backend)  # fmt: skip
    cmd = codex_command(args.codex, args.model, proxy.url, system_file, server, args.effort)
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV and not k.startswith("OTEL_")}
    exit_error = None
    events: list[dict[str, Any]] = []
    start = time.monotonic()
    stderr_log = open(ep_dir / "stderr.txt", "wb")  # noqa: SIM115
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=scratch, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=stderr_log, start_new_session=True, limit=64 << 20,
    )  # fmt: skip
    proc.stdin.write(row["prompt"].encode())
    await proc.stdin.drain()
    proc.stdin.close()
    stream_log = open(ep_dir / "stream.jsonl", "w")  # noqa: SIM115
    deadline = start + args.episode_timeout
    try:
        while True:
            line_task = asyncio.ensure_future(proc.stdout.readline())
            stop_task = asyncio.ensure_future(stop_event.wait())
            done, _ = await asyncio.wait({line_task, stop_task}, timeout=max(0.0, deadline - time.monotonic()),
                                         return_when=asyncio.FIRST_COMPLETED)  # fmt: skip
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
                    exit_error = f"codex exited with code {code}: {(ep_dir / 'stderr.txt').read_text()[-1000:]}"
                break
            stream_log.write(line.decode(errors="replace"))
            stream_log.flush()
            with contextlib.suppress(ValueError):
                events.append(json.loads(line))
            if proxy.submitted():
                proxy.stop("submitted", "")
                break
    finally:
        await _kill_group(proc)
        stream_log.close()
        stderr_log.close()
        proxy.close()
    wall_s = time.monotonic() - start
    if not record_file.exists():
        episode = Episode(LabSpec.from_json(row["answer"]))
        rec = mcp_env.build_record(row, sample, episode, end_reason="error", error=None, turns=0, tool_calls=0,
                                   wall_s=wall_s, date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                   messages=[])  # fmt: skip
    else:
        rec = json.loads(record_file.read_text())
    stop = proxy.stopped
    if stop is None and exit_error is None:  # Codex reported a failed turn on its stream
        failed = [e for e in events if e.get("type") in ("turn.failed", "error")]
        if failed:
            exit_error = f"codex: {json.dumps(failed[-1])[:800]}"
    if rec.get("agent_io_blob") != mcp_env.AGENT_IO_BLOB:
        stop = ("guard", f"agent_io.py changed during the run (server {rec.get('agent_io_blob')})")
    last_kind = proxy.responses[-1].kind() if proxy.responses else None
    end_reason, error = end_reason_of(stop, submitted=rec.get("submission") is not None, last_kind=last_kind,
                                      exit_error=exit_error)  # fmt: skip
    usage = [r.usage for r in proxy.responses]
    prompt_tokens = sum(int(u.get("input_tokens") or 0) for u in usage)
    cached = sum(int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0) for u in usage)
    reasoning = sum(int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0) for u in usage)
    rec.update(
        {
            "model": f"codex/{args.model}",
            "end_reason": end_reason,
            "error": error,
            "turns": proxy.turns,
            "text_turns": int(end_reason == "text_turn_end"),
            "unproductive_turns": proxy.unproductive,
            "wall_s": round(wall_s, 2),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached,
            "completion_tokens": proxy.generated,
            "reasoning_chars": 0,
            "finish_length": sum(r.cut for r in proxy.responses),
            "dropped_calls": sum(r.dropped_calls for r in proxy.responses),
            "tool_name_artifacts": rec.get("tool_name_artifacts", 0) + sum(r.name_artifacts for r in proxy.responses),
            "usd": None,  # nothing is billed per token on the subscription
            "served_model": sorted({r.model for r in proxy.responses if r.model}),
            **harness,
            "temperature": None,
            "harness": {
                "name": "codex",
                "cli_version": args.codex_version,
                "agent_io_blob": mcp_env.AGENT_IO_BLOB,
                "requested_model": args.model,
                "effort": args.effort,
                "max_tokens": args.max_tokens,
                "reasoning_tokens": reasoning,
                "request": proxy.request_settings,
                "stripped": sorted(proxy.stripped),
                "rate_limit_headers": proxy.rate_headers,
                "side_requests": proxy.side_requests,
                "upstream_errors": proxy.upstream_errors[:5],
                "nudges": len(proxy.nudges),
                "cut_calls": sum(r.cut_calls for r in proxy.responses),
            },
            "messages": proxy.messages() or [{"role": "user", "content": row["prompt"]}],
        }
    )
    if error and error.startswith(FATAL_ERRORS):
        raise RunStopped(rec)
    return rec


def usage_of(rec: dict[str, Any]) -> float | None:
    """The highest ChatGPT usage window (0 to 1) the episode's last response reported, or None."""
    values = []
    for k, v in ((rec.get("harness") or {}).get("rate_limit_headers") or {}).items():
        if k.endswith("used-percent"):
            with contextlib.suppress(ValueError):
                values.append(float(v) / 100)
    return max(values, default=None)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Codex model id (e.g. gpt-6.2-sol, gpt-6.2-astra).")
    p.add_argument("--split", default="dev", choices=("dev", "test", "flicker"),
                   help="test = Panel T (PREREGISTRATION 13); flicker = Panel F.")  # fmt: skip
    p.add_argument("--data", default=None, help="Episode rows (.jsonl); default: <split>.jsonl in the data dir.")
    p.add_argument("--n", type=int, default=None, help="Episodes: N rows from --start (default: all).")
    p.add_argument("--start", type=int, default=0, help="The first row.")
    p.add_argument("--subset", type=int, default=None,
                   help="Run leaderboard.py's fixed stratified subset of this many rows of the file (Table B).")  # fmt: skip
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="Run at most this many of the selected episodes.")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=agent_io.DEFAULT_MAX_TURNS)
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="Output tokens per turn, as gate0's flag.")
    p.add_argument("--max-episode-tokens", type=int, default=EPISODE_TOKENS)
    p.add_argument("--answer-tokens", type=int, default=ANSWER_TOKENS)
    p.add_argument("--effort", default=None, help="model_reasoning_effort; default: Codex's own for the model.")
    p.add_argument("--stop-usage", type=float, default=0.8,
                   help="Start no new episode once a ChatGPT usage window reports this fraction used.")  # fmt: skip
    p.add_argument("--python-backend", choices=("docker", "modal", "local"), default="docker")
    p.add_argument("--episode-timeout", type=float, default=EPISODE_TIMEOUT_S)
    p.add_argument("--codex", default=shutil.which("codex") or "codex")
    p.add_argument("--out", default=None, help=f"JSONL of records, under {CLOSED_DIR} (default: named by model).")
    args = p.parse_args(argv)
    args.data = str(Path(args.data or DATA_DIR / f"{args.split}.jsonl").expanduser().resolve())
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    name = f"codex_{safe}_{args.split}" + (f"_subset{args.subset}" if args.subset else "")
    args.out = Path(args.out or CLOSED_DIR / f"{name}.jsonl").expanduser().resolve()
    if CLOSED_DIR.resolve() not in args.out.parents:
        p.error(f"--out must lie under {CLOSED_DIR}: closed-model records are eval only")
    if importlib.util.find_spec("mcp") is None:
        p.error("the MCP SDK is missing: run under `uv run --no-project --with mcp==2.3.0 ...` (see the docstring)")
    return args


async def _run(args: argparse.Namespace, rows: list[dict[str, Any]]) -> str | None:
    run_dir = RUNS_DIR / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}"
    run_dir.mkdir(parents=True)
    harness = {"git_commit": gate0.git_commit(), "data_sha256": gate0.data_sha256(args, rows),
               "max_tokens": args.max_tokens, "max_episode_tokens": args.max_episode_tokens or None,
               "answer_tokens": args.answer_tokens, "reasoning_effort": args.effort, "extra_body": None}  # fmt: skip
    done = {(r["row"], r["sample"]) for r in read_records(args.out)}
    todo = [(row, s) for row in rows for s in range(args.samples) if (row["_index"], s) not in done]
    if args.limit is not None:
        todo = todo[: max(0, args.limit)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": f"codex/{args.model}", "total": len(rows) * args.samples, "done_before": len(done),
            "rows": [r["_index"] for r in rows], "started": time.time(), "pid": os.getpid(), "base_url": "codex",
            "split": args.split, "data": args.data, "run_dir": str(run_dir), "harness": harness}  # fmt: skip
    Path(f"{args.out}.meta.json").write_text(json.dumps(meta))
    logger.info("%d episodes to run now (%d of %d already in %s)", len(todo), len(done), meta["total"], args.out)
    sem = asyncio.Semaphore(args.concurrency)
    task = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    stopped: str | None = None
    with open(args.out, "a") as out, open(f"{args.out}.attempts.jsonl", "a") as attempts:

        async def one(row: dict[str, Any], sample: int) -> None:
            nonlocal stopped
            async with sem:
                rec = None
                for attempt in range(gate0.MAX_EPISODE_RETRIES + 1):
                    if stopped:
                        return
                    try:
                        rec = await run_episode(args, row, sample, run_dir, harness)
                    except RunStopped as e:
                        stopped = stopped or e.args[0]["error"]
                        attempts.write(json.dumps({**e.args[0], "retries": attempt}) + "\n")
                        attempts.flush()
                        return
                    rec["retries"] = attempt
                    usage = usage_of(rec)
                    if usage is not None and usage >= args.stop_usage and not stopped:
                        stopped = f"ChatGPT usage {usage:.2f} reached --stop-usage {args.stop_usage:g}"
                    if rec["error"] is None:
                        break
                    attempts.write(json.dumps(rec) + "\n")
                    attempts.flush()
                    logger.warning("row %s sample %d attempt %d: %s", row["_index"], sample, attempt + 1, rec["error"])
                out.write(json.dumps(rec) + "\n")
                out.flush()
                logger.info(
                    "row %s sample %d: %s, %d turns, %d+%d tokens, %.0fs, usage %s%s", row["_index"], sample,
                    rec["end_reason"], rec["turns"], rec["prompt_tokens"], rec["completion_tokens"], rec["wall_s"],
                    usage_of(rec), f" ({rec['error']})" if rec["error"] else "",
                )  # fmt: skip

        await asyncio.gather(*(one(row, s) for row, s in todo))
    return stopped


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _parse(argv)
    rows = _load_rows(args)
    import subprocess  # noqa: PLC0415

    args.codex_version = subprocess.run([args.codex, "--version"], capture_output=True, text=True).stdout.strip()
    try:
        stopped = asyncio.run(_run(args, rows))
    except asyncio.CancelledError:
        raise SystemExit("interrupted: the running episodes were stopped and not recorded; rerun to resume") from None
    keys = {(r["_index"], s) for r in rows for s in range(args.samples)}
    results = [r for r in read_records(args.out) if (r["row"], r["sample"]) in keys]
    summary = {
        "model": f"codex/{args.model}",
        "out": str(args.out),
        "episodes": len(results),
        "of": len(keys),
        "success": sum(bool(r.get("success")) for r in results),
        "errors": sum(r.get("error") is not None for r in results),
        "stopped": stopped,
    }
    print(json.dumps(summary))  # noqa: T201
    if stopped:
        raise SystemExit(2)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
