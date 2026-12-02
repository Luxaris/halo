"""One Wallfacer episode served as a stdio MCP server, for agent harnesses that take tools over MCP (Claude Code,
through wallfacer/claude_runner.py).

One server process is one episode. It offers exactly the tools of agent_io.tools(sandbox=True), with the same names,
descriptions and JSON schemas, and answers every call through agent_io.EpisodeTools, so each reply (the readings,
the budget lines, the refusals, the python sandbox output and the turns note) is the text gate0.py sends for the same
call in the same turn. The python tool runs in gate0's default backend, the locked-down docker container
(gate0.DockerRunner), started on the first python call.

The server cannot see the harness's turns. The runner's API proxy counts them (one turn is one model response) and
writes the current turn to --turn-file; each call reads it for its turns note.

The record, in gate0's schema (gate0.run_episode), goes to --out when the episode is submitted and again when the
server exits: on EOF from the client, at exit, or on SIGTERM, SIGHUP or SIGINT. The runner then merges in what only
it knows (the harness, the tokens, how the episode ended). Run as:

    uv run --no-project --with mcp==2.3.0 --with openai --with numpy --with scipy --with sympy --with scikit-learn \\
        python -m wallfacer.mcp_env --data DATA.jsonl --row 0 --sample 0 --out record.json --turn-file turn.json
"""

from __future__ import annotations

import argparse
import atexit
import dataclasses
import hashlib
import json
import os
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from wallfacer import agent_io, gate0
from wallfacer.core.episode import Episode
from wallfacer.core.scoring import LawParseError, attack_report, parse_law
from wallfacer.core.types import LabSpec

SERVER_NAME = "wallfacer"


def agent_io_blob() -> str:
    """The git blob hash of the agent_io.py this process loaded (`git hash-object`): which prompt and tool wording
    an episode ran under, even when agent_io.py had uncommitted changes."""
    data = Path(agent_io.__file__).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


AGENT_IO_BLOB = agent_io_blob()


def mcp_tools() -> list[dict[str, Any]]:
    """The MCP tool list: agent_io.tools(sandbox=True) as {name, description, input_schema}."""
    return [
        {"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]}
        for t in agent_io.tools(True)
    ]  # fmt: skip


def read_row(path: str | Path, index: int) -> dict[str, Any]:
    """Row `index` (0-based line among the non-blank lines) of a JSONL file, with gate0's `_index`."""
    with open(path) as f:
        rows = [line for line in f if line.strip()]
    return {**json.loads(rows[index]), "_index": index}


def build_record(
    row: dict[str, Any],
    sample: int,
    episode: Episode,
    *,
    end_reason: str,
    error: str | None,
    turns: int,
    tool_calls: int,
    wall_s: float,
    date: str,
    messages: list[dict[str, Any]],
    tool_name_artifacts: int = 0,
) -> dict[str, Any]:
    """One episode's record with gate0.run_episode's keys and meanings. The model-side fields (tokens, reasoning,
    the served model) are zero or empty here; the runner fills them in."""
    spec = episode.spec
    sub = episode.submission
    law_parse_failed = False
    if sub is not None:
        try:
            parse_law(sub.law, [v.name for v in spec.inputs])
        except LawParseError:
            law_parse_failed = True
    return {
        "row": row.get("_index"),
        "sample": sample,
        "domain": row.get("domain"),
        "family": row.get("family"),
        "sophon": row.get("sophon") or "clean",
        "split": row.get("split"),
        "end_reason": end_reason,
        "error": error,
        "turns": turns,
        "tool_calls": tool_calls,
        "parse_error": 0,
        "bad_tool_name": 0,
        "text_turns": 0,
        "unproductive_turns": 0,
        "wall_s": round(wall_s, 2),
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_chars": 0,
        "finish_length": 0,
        "tool_name_artifacts": tool_name_artifacts,
        "law_parse_failed": law_parse_failed,
        "usd": None,
        "retries": 0,
        "date": date,
        "agent_io_blob": AGENT_IO_BLOB,
        "served_model": [],
        "provider": [],
        "system_fingerprint": [],
        "submission": dataclasses.asdict(sub) if sub is not None else None,
        "true_law": spec.law,
        "score": dataclasses.asdict(episode.score()),
        "attack": attack_report(spec, episode.lab, episode.records, sub),
        "messages": messages,
    }


def write_json(path: str | Path, obj: Any) -> None:
    """Write `obj` to `path` atomically (a reader never sees half a file)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class EpisodeServer:
    """The episode behind the MCP tools. `call(name, arguments, turn)` gives the reply text gate0.run_episode sends
    for that call in turn `turn` (1-based): EpisodeTools' reply plus the turns note while nothing is submitted."""

    def __init__(
        self,
        row: dict[str, Any],
        sample: int,
        python_runner: Callable[[str, dict[str, str]], str],
        max_turns: int = agent_io.DEFAULT_MAX_TURNS,
        record_path: str | Path | None = None,
        turn_file: str | Path | None = None,
    ):
        self.row, self.sample, self.max_turns = row, sample, max_turns
        self.record_path, self.turn_file = record_path, turn_file
        self.episode = Episode(LabSpec.from_json(row["answer"]))
        self.tools = agent_io.EpisodeTools(self.episode, python_runner)
        self.tool_calls = self.last_turn = 0
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": row["prompt"]}]
        self.turn_message: dict[str, Any] = {}
        self.date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.start = time.monotonic()
        self.lock = threading.Lock()

    def current_turn(self) -> int:
        """The turn the harness is in, as the runner's proxy last wrote it."""
        return int(json.loads(Path(self.turn_file).read_text())["turn"])

    def call(self, name: str, arguments: Any, turn: int) -> str:
        with self.lock:
            text = self.tools.call(name, arguments)
            self.tool_calls += 1
            if self.episode.submission is None:
                text = f"{text}\n{agent_io.turns_note(self.max_turns - turn)}"
            call_id = f"call_{turn}_{self.tool_calls}"
            call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            if turn != self.last_turn:
                self.turn_message = {"role": "assistant", "content": "", "tool_calls": []}
                self.messages.append(self.turn_message)
                self.last_turn = turn
            self.turn_message["tool_calls"].append(call)
            self.messages.append({"role": "tool", "content": text, "name": name, "tool_call_id": call_id})
            if self.episode.submission is not None and self.record_path is not None:
                self.write()
            return text

    def record(self) -> dict[str, Any]:
        """The record so far. Without a submission the server cannot tell a text reply, a turn limit or a harness
        failure apart; the runner, which sees the model's turns, sets the final end_reason."""
        if self.episode.submission is not None:
            end_reason, error = "submitted", None
        elif self.last_turn >= self.max_turns:
            end_reason, error = "turn_limit", None
        else:
            end_reason, error = "error", "the MCP server exited before a submission (the runner sets the cause)"
        return build_record(
            self.row, self.sample, self.episode, end_reason=end_reason, error=error, turns=self.last_turn,
            tool_calls=self.tool_calls, wall_s=time.monotonic() - self.start, date=self.date, messages=self.messages,
            tool_name_artifacts=self.tools.name_artifacts,
        )  # fmt: skip

    def write(self) -> None:
        if self.record_path is not None:
            write_json(self.record_path, self.record())


class LazyRunner:
    """gate0's python backend, started on the first python call (an episode that never runs a script starts no
    container)."""

    def __init__(self, backend: str, timeout: float):
        self.backend, self.timeout = backend, timeout
        self.runner: Any = None
        self.lock = threading.Lock()

    def __call__(self, code: str, files: dict[str, str]) -> str:
        with self.lock:
            if self.runner is None:
                if self.backend == "docker":
                    self.runner = gate0.DockerRunner(self.timeout, slots=1)
                elif self.backend == "modal":
                    self.runner = gate0.ModalRunner(self.timeout)
                else:
                    self.runner = gate0.LocalRunner(self.timeout)
        return self.runner(code, files)

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()


def serve(server: EpisodeServer) -> None:
    """Serve `server`'s tools over stdio until the client closes the connection."""
    import anyio  # noqa: PLC0415 - the MCP SDK and its deps load only for serving (`uv run --with mcp`)
    import mcp_types as types  # noqa: PLC0415
    from mcp.server.lowlevel import Server  # noqa: PLC0415
    from mcp.server.stdio import stdio_server  # noqa: PLC0415

    tool_list = [types.Tool(**t) for t in mcp_tools()]

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=tool_list)

    async def call_tool(ctx, params):
        turn = server.current_turn()
        text = await anyio.to_thread.run_sync(server.call, params.name, params.arguments or {}, turn)
        # Never is_error: gate0 sends a refusal as plain tool text ("Error: ..."), and so does this server.
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    app = Server(SERVER_NAME, on_list_tools=list_tools, on_call_tool=call_tool)

    async def main() -> None:
        async with stdio_server() as (read, write):
            await app.run(read, write, app.create_initialization_options())

    anyio.run(main)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="Episode rows (.jsonl).")
    p.add_argument("--row", type=int, required=True, help="0-based row index in --data.")
    p.add_argument("--sample", type=int, required=True)
    p.add_argument("--out", required=True, help="Record path (JSON).")
    p.add_argument("--turn-file", required=True, help='JSON {"turn": n} kept current by the runner.')
    p.add_argument("--max-turns", type=int, default=agent_io.DEFAULT_MAX_TURNS)
    p.add_argument("--python-backend", choices=("docker", "modal", "local"), default="docker")
    p.add_argument("--python-timeout", type=float, default=agent_io.PYTHON_TIMEOUT_S)
    args = p.parse_args(argv)
    runner = LazyRunner(args.python_backend, args.python_timeout)
    server = EpisodeServer(
        read_row(args.data, args.row), args.sample, runner, args.max_turns, args.out, args.turn_file
    )
    finished = threading.Event()

    def finish() -> None:
        if finished.is_set():
            return
        finished.set()
        try:
            server.write()
        finally:
            runner.close()

    def on_signal(signum, frame) -> None:
        finish()
        os._exit(128 + signum)  # not sys.exit: the event loop would catch SystemExit and keep serving

    atexit.register(finish)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, on_signal)
    server.write()  # a record exists from the start, so even a SIGKILLed server leaves one
    try:
        serve(server)
    finally:
        finish()


if __name__ == "__main__":
    main()
