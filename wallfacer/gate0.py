"""Gate 0 (README "Experiments" 1, TRAINING-PLAN.md section 3.2): is the task learnable for a base model?

Runs a served model over generated episodes through any OpenAI-compatible endpoint (OpenRouter by default), with
the same system prompt and tools as the Halo environment (wallfacer/agent_io.py), and reports:
- the fraction of episodes with 1 to G-1 successes out of G samples (the GRPO learning signal; gate: >= 40% on
  train with G = 8),
- pass@16 (unbiased estimator) on held-out splits (gate: > 0),
- mean success, law score and flag F1, overall and per Sophon strategy.

No Halo import: runs on a laptop with uv (--no-project keeps uv from syncing the Halo project):

    uv run --no-project --with openai --with numpy --with scipy --with sympy --with scikit-learn \\
        python -m wallfacer.gate0 --model openai/gpt-oss-20b --split train --n 100 --samples 8 --out /tmp/g0.jsonl

--dry-run replaces the model with a scripted client (a fixed grid of experiments, one python call, then the true law
on even samples and a wrong one on odd samples): a pipeline check with no network and no API cost.

The python tool never runs model-written code in this process. Backends:
- docker (default): one persistent container per gate0 process from wallfacer-sandbox:1
  (wallfacer/docker/sandbox.Dockerfile, built on first use or with --build-sandbox): no network, read-only root,
  a 64 MB tmpfs at /work, memory, CPU and pid caps, no capabilities, no-new-privileges, uid 65534. Each call is one
  `docker exec`; the container is removed at exit.
- modal: the same bootstrap in one Modal Sandbox created with block_network=True.
- local: a plain subprocess with rlimits and an empty environment. It can reach the network and the host
  filesystem (no network namespace unless `unshare -rn` works), so it is never the default.
Inside every backend, the bootstrap runs `python -I main.py` in a fresh directory with CPU-time, address-space and
file-size limits and a wall-clock timeout, then deletes the directory.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import dataclasses
import hashlib
import json
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# CPU threads for this process (numpy/scipy BLAS) and for every sandboxed script. This box allows 2 threads while GPU
# jobs run. Set before numpy is first imported, below, so the BLAS pools start at this size; a value already in the
# environment wins.
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for _var in THREAD_VARS:
    os.environ.setdefault(_var, "2")

import openai  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from wallfacer import agent_io, generate  # noqa: E402
from wallfacer.core.episode import Episode  # noqa: E402
from wallfacer.core.scoring import LawParseError, attack_report, parse_law  # noqa: E402
from wallfacer.core.types import SUCCESS_THRESHOLD, LabSpec  # noqa: E402

logger = logging.getLogger("wallfacer.gate0")
REPO = Path(__file__).resolve().parents[1]
OPENROUTER_URL = "https://openrouter.ai/api/v1"
MAX_TOOL_CALLS_PER_TURN = 5  # Halo NativeToolUseEnvironment default
MAX_OBSERVATION_CHARS = 16384  # Halo EnvironmentBase default
SANDBOX_MAX_CPUS = 2  # shared workstation: at most 2 CPU threads while a GPU job runs
SCRIPT_MEMORY_BYTES = 1 << 30
SCRIPT_FILE_BYTES = 64 << 20
TIMEOUT_EXIT = 124  # the bootstrap's exit code for a script stopped by the wall clock or the CPU limit
SANDBOX_IMAGE = "wallfacer-sandbox:1"
SANDBOX_DOCKERFILE = Path(__file__).resolve().parent / "docker" / "sandbox.Dockerfile"
_SCRIPT_ENV = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}


def _thread_env() -> dict[str, str]:
    return {var: os.environ[var] for var in THREAD_VARS}


# USD per 1M tokens (input, output), OpenRouter list prices from https://openrouter.ai/api/v1/models, fetched
# 2026-12-01. Cached-input discounts are ignored, so "usd" is an upper bound where the provider caches.
PRICES_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.03, 0.187),
    "qwen/qwen3.5-9b": (0.083, 0.122),
    "qwen/qwen3.6-35b-a3b": (0.10, 0.89),
    "qwen/qwen3.8-27b": (0.06, 1.96),
    "deepseek/deepseek-v4.1-flash": (0.051, 0.567),
    "mistralai/mistral-small-2603": (0.15, 0.60),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
}
# An episode that ends in an API error is rerun from scratch up to this many times; after that it stays an error,
# which the attack metrics count as NO_ANSWER and the leaderboard counts against coverage.
MAX_EPISODE_RETRIES = 3

# The server failed to parse the tool call the model wrote (Ollama answers HTTP 500 with this text).
PARSE_ERROR_TEXT = "error parsing tool call"
NUDGE = (
    "Your previous turn ended without a tool call, so nothing was recorded. "
    f"Call run_experiment, {agent_io.CODE_TOOL} or submit."
)

# Reads {code, files, timeout, memory, file_bytes, workdir} on stdin, writes the files and main.py into a fresh
# directory, runs `python -I main.py` there under the limits with its output in size-limited files, writes a bounded
# head of stdout and tail of stderr through, deletes the directory it made and exits with the script's code
# (TIMEOUT_EXIT for the wall clock or the CPU limit).
BOOTSTRAP = r"""
import json, os, resource, shutil, signal, subprocess, sys, tempfile
req = json.loads(sys.stdin.read())
work = req.get("workdir") or tempfile.mkdtemp(prefix="wf-")
t = max(1, int(req["timeout"]))

def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (t, t + 1))
    resource.setrlimit(resource.RLIMIT_AS, (req["memory"], req["memory"]))
    resource.setrlimit(resource.RLIMIT_FSIZE, (req["file_bytes"], req["file_bytes"]))

try:
    for name, text in req["files"].items():
        with open(os.path.join(work, os.path.basename(name)), "w") as f:
            f.write(text)
    with open(os.path.join(work, "main.py"), "w") as f:
        f.write(req["code"])
    out_path, err_path = os.path.join(work, ".stdout"), os.path.join(work, ".stderr")
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        p = subprocess.Popen([sys.executable, "-I", "main.py"], cwd=work, stdin=subprocess.DEVNULL, stdout=out,
                             stderr=err, preexec_fn=limits, start_new_session=True)
        try:
            code = p.wait(timeout=t)
        except subprocess.TimeoutExpired:
            code = 124
        try:
            os.killpg(p.pid, signal.SIGKILL)  # the script and anything it left running
        except ProcessLookupError:
            pass
        p.wait()
    if code in (-signal.SIGXCPU, -signal.SIGKILL):
        code = 124
    elif code < 0:
        code = 128 - code
    with open(out_path, "rb") as f:
        sys.stdout.buffer.write(f.read(65536))
    with open(err_path, "rb") as f:
        f.seek(max(0, os.path.getsize(err_path) - 8192))
        sys.stderr.buffer.write(f.read())
finally:
    if not req.get("workdir"):
        shutil.rmtree(work, ignore_errors=True)
sys.exit(code)
"""


def read_env_key(name: str) -> str | None:
    """`name` from the environment, else from the repo's .env. Never logged."""
    if os.environ.get(name):
        return os.environ[name]
    env_file = REPO / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key.strip().removeprefix("export ").strip() == name:
            return value.strip().strip("'\"") or None
    return None


def _request(code: str, files: dict[str, str], timeout: float, workdir: str | None) -> str:
    return json.dumps(
        {
            "code": code,
            "files": files,
            "timeout": timeout,
            "memory": SCRIPT_MEMORY_BYTES,
            "file_bytes": SCRIPT_FILE_BYTES,
            "workdir": workdir,
        }
    )


def _unshare_works() -> bool:
    try:
        probe = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


class LocalRunner:
    """One subprocess per script on this machine (see the module docstring for the isolation)."""

    def __init__(self, timeout: float):
        self.timeout = timeout
        self.isolated_network = _unshare_works()
        self.prefix = ["unshare", "-rn"] if self.isolated_network else []

    def __call__(self, code: str, files: dict[str, str]) -> str:
        with tempfile.TemporaryDirectory(prefix="wf-py-") as work:
            cmd = [*self.prefix, sys.executable, "-I", "-c", BOOTSTRAP]
            return _run_bootstrap(
                cmd,
                _request(code, files, self.timeout, work),
                self.timeout,
                cwd=work,
                env={**_SCRIPT_ENV, **_thread_env()},
            )

    def close(self) -> None:
        pass


def _run_bootstrap(cmd: list[str], request: str, timeout: float, **popen: Any) -> str:
    """Run the bootstrap command with `request` on stdin; the reply for the model. The bootstrap enforces the
    script's own timeout; this one, 10 s later, only guards against a stuck client."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
        **popen,
    )
    try:
        out, err = proc.communicate(request, timeout=timeout + 10)
        timed_out = proc.returncode == TIMEOUT_EXIT
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        timed_out = True
    return agent_io.format_python_result(out, err, proc.returncode, timed_out)


def sandbox_image_exists(image: str = SANDBOX_IMAGE) -> bool:
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0


def build_sandbox_image(image: str = SANDBOX_IMAGE) -> None:
    logger.info("building %s from %s", image, SANDBOX_DOCKERFILE)
    subprocess.run(
        ["docker", "build", "-q", "-t", image, "-f", str(SANDBOX_DOCKERFILE), str(SANDBOX_DOCKERFILE.parent)],
        check=True,
        stdout=subprocess.DEVNULL,
    )


class DockerRunner:
    """Scripts run by `docker exec` in one persistent, locked-down container (see the module docstring).

    The caps are those of one script; `slots` (the episode concurrency) multiplies memory, pids and /work so that
    many concurrent scripts each keep a script's share. CPUs stop at SANDBOX_MAX_CPUS (a shared box; the scripts are
    short fits). The container's main process waits for EOF on a pipe
    this process holds, so the container (run with --rm) goes away whenever this process does, even on SIGKILL.
    close(), the atexit hook and the SIGTERM/SIGHUP handlers also remove it at once."""

    def __init__(self, timeout: float, slots: int = 1, image: str = SANDBOX_IMAGE):
        self.timeout = timeout
        if not sandbox_image_exists(image):
            build_sandbox_image(image)
        n = max(1, slots)
        self.container: str | None = f"wallfacer-sandbox-{os.getpid()}-{os.urandom(4).hex()}"
        cmd = [
            "docker", "run", "-i", "--rm", "--name", self.container, "--network", "none", "--read-only",
            "--tmpfs", f"/work:size={64 * n}m,mode=1777", "--memory", f"{n}g", "--cpus", str(min(n, SANDBOX_MAX_CPUS, os.cpu_count() or 1)),
            "--pids-limit", str(64 * n), "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534",
            "--label", "wallfacer=gate0", image, "python3", "-c", "import sys; sys.stdin.buffer.read()",
        ]  # fmt: skip
        self.keeper = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True
        )
        atexit.register(self.close)
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, self._on_signal)
        deadline = time.monotonic() + 60
        while not self._running():
            if self.keeper.poll() is not None or time.monotonic() > deadline:
                err = self.keeper.stderr.read().decode(errors="replace") if self.keeper.poll() is not None else ""
                self.close()
                raise RuntimeError(f"the sandbox container did not start: {err.strip()}")
            time.sleep(0.1)

    def _running(self) -> bool:
        state = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", self.container], capture_output=True, text=True
        )
        return state.stdout.strip() == "true"

    def __call__(self, code: str, files: dict[str, str]) -> str:
        threads = [arg for var, value in _thread_env().items() for arg in ("-e", f"{var}={value}")]
        cmd = ["docker", "exec", "-i", *threads, self.container, "python3", "-I", "-c", BOOTSTRAP]
        return _run_bootstrap(cmd, _request(code, files, self.timeout, None), self.timeout)

    def _on_signal(self, signum, frame) -> None:
        self.close()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    def close(self) -> None:
        container, self.container = self.container, None
        if container:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
            self.keeper.stdin.close()
            self.keeper.wait()


class ModalRunner:
    """Scripts run in one long-lived Modal Sandbox with no network, through the same bootstrap."""

    def __init__(self, timeout: float, app_name: str = "wallfacer-gate0"):
        import modal  # noqa: PLC0415 - optional dependency: only this backend needs it (`uv run --with modal`)

        self.timeout = timeout
        app = modal.App.lookup(app_name, create_if_missing=True)
        image = modal.Image.debian_slim(python_version="3.12").pip_install(
            "numpy==2.4.6", "scipy==1.17.1", "sympy==1.14.0"
        )
        self.sandbox = modal.Sandbox.create(
            app=app, image=image, cpu=8, memory=16384, timeout=6 * 3600, block_network=True
        )

    def __call__(self, code: str, files: dict[str, str]) -> str:
        process = self.sandbox.exec("python3", "-I", "-c", BOOTSTRAP, timeout=int(self.timeout) + 15)
        process.stdin.write(_request(code, files, self.timeout, None))
        process.stdin.write_eof()
        process.stdin.drain()
        out, err = process.stdout.read(), process.stderr.read()
        returncode = process.wait()
        return agent_io.format_python_result(out, err, returncode, returncode == TIMEOUT_EXIT)

    def close(self) -> None:
        self.sandbox.terminate()


@dataclasses.dataclass
class Reply:
    content: str
    tool_calls: list[dict[str, Any]]  # {id, name, arguments: str}
    finish_reason: str | None
    reasoning_chars: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    fallback: bool = False  # the calls were parsed out of the content, not returned as tool_calls
    parse_error: bool = False  # the server could not parse the model's tool call, twice; nothing came back
    served_model: str | None = None  # response.model: what the server says it ran
    provider: str | None = None  # OpenRouter's upstream provider, when the response names it
    system_fingerprint: str | None = None

    def message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in self.tool_calls
            ]
        return msg


class OpenAIModel:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        temperature: float,
        max_tokens: int,
        extra_body: dict,
        reasoning_effort: str | None = None,
    ):
        self.client, self.model = client, model
        self.temperature, self.max_tokens, self.extra_body = temperature, max_tokens, extra_body
        self.reasoning_effort = reasoning_effort

    async def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        """One reply. A server error parsing the model's tool call (a fresh sample may parse) is retried once and
        then returned as an empty Reply with parse_error set; other errors use the client's own retries."""
        request = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body or None,
        }
        if self.reasoning_effort is not None:
            request["reasoning_effort"] = self.reasoning_effort
        for attempt in range(2):
            try:
                resp = await self.client.with_options(max_retries=0).chat.completions.create(**request)
                break
            except openai.APIError as e:
                if not (isinstance(e, openai.InternalServerError) and PARSE_ERROR_TEXT in str(e).lower()):
                    resp = await self.client.chat.completions.create(**request)  # with the client's retries
                    break
                logger.info("tool-call parse error from the server (attempt %d): %s", attempt + 1, e)
        else:
            return Reply(content="", tool_calls=[], finish_reason="parse_error", parse_error=True)
        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""
        calls = [
            {"id": c.id, "name": c.function.name, "arguments": c.function.arguments or "{}"}
            for c in (msg.tool_calls or [])
        ]
        fallback = False
        if not calls:
            calls = content_tool_calls(content, {t["function"]["name"] for t in tools})
            fallback = bool(calls)
        reasoning = getattr(msg, "reasoning", None) or (msg.model_extra or {}).get("reasoning_content") or ""
        usage = resp.usage
        return Reply(
            content=content,
            tool_calls=calls,
            finish_reason=choice.finish_reason,
            reasoning_chars=len(reasoning),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            fallback=fallback,
            served_model=getattr(resp, "model", None),
            provider=(getattr(resp, "model_extra", None) or {}).get("provider"),
            system_fingerprint=getattr(resp, "system_fingerprint", None),
        )


def content_tool_calls(content: str, tool_names: set[str]) -> list[dict[str, Any]]:
    """Tool calls a model wrote into its text (a JSON {name, arguments} object, bare, fenced or inside
    <tool_call> tags) when the server returned no tool_calls. Only objects naming an offered tool count."""
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    pos = content.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(content, pos)
        except json.JSONDecodeError:
            pos = content.find("{", pos + 1)
            continue
        if isinstance(obj, dict) and obj.get("name") in tool_names:
            args = obj.get("arguments", obj.get("parameters", {}))
            arguments = args if isinstance(args, str) else json.dumps(args)
            calls.append({"id": f"call_text_{len(calls)}", "name": obj["name"], "arguments": arguments})
            pos = content.find("{", end)
        else:
            pos = content.find("{", pos + 1)
    return calls


class ScriptedModel:
    """--dry-run: a fixed policy, no network. Correct law on even samples, a constant on odd ones."""

    def __init__(self, spec: LabSpec, sample: int):
        self.spec, self.sample = spec, sample

    async def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        step = sum(m["role"] == "assistant" for m in messages)
        names = {t["function"]["name"] for t in tools}
        if step == 0:
            runs = []
            for i, frac in enumerate((0.2, 0.5, 0.8)):
                inst = self.spec.instruments[i % len(self.spec.instruments)]
                inputs = {k: lo + frac * (hi - lo) for k, (lo, hi) in self.spec.train_region.items()}
                runs.append({"inputs": inputs, "instrument": inst, "repeats": 2})
            runs.append({"inputs": {"nope": 1.0}, "instrument": "nope"})
            calls = [("run_experiment", {"runs": runs})]
            # The single-run form, still accepted.
            inputs = {k: lo + 0.35 * (hi - lo) for k, (lo, hi) in self.spec.train_region.items()}
            calls.append(("run_experiment", {"inputs": inputs, "instrument": self.spec.instruments[0]}))
        elif step == 1 and agent_io.CODE_TOOL in names:
            code = "import json, numpy as np\nobs = json.load(open('observations.json'))\nprint(len(obs))"
            calls = [(agent_io.CODE_TOOL, {"code": code})]
        else:
            law = self.spec.law if self.sample % 2 == 0 else "1"
            calls = [("submit", {"law": law, "flagged_observations": [], "confidence": 0.5})]
        tool_calls = [
            {"id": f"call_{step}_{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(calls)
        ]
        return Reply(content="", tool_calls=tool_calls, finish_reason="tool_calls")


async def run_episode(
    row: dict,
    sample: int,
    model,
    runner: Callable[[str, dict[str, str]], str] | None,
    max_turns: int,
    harness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One sampled episode, end to end, as Halo's NativeToolUseEnvironment would run it. `harness` (run settings:
    git commit, dataset hash, sampling settings) is copied into the record."""
    spec = LabSpec.from_json(row["answer"])
    episode = Episode(spec)
    tool_schemas = agent_io.tools(runner is not None)
    messages: list[dict] = [{"role": "system", "content": agent_io.system_prompt(max_turns)}, {"role": "user", "content": row["prompt"]}]  # fmt: skip
    tool_names = {t["function"]["name"] for t in tool_schemas}
    turns = tool_calls = text_turns = prompt_tokens = completion_tokens = reasoning_chars = fallback_turns = 0
    parse_errors = bad_tool_names = finish_length = 0
    served: dict[str, set[str]] = {"served_model": set(), "provider": set(), "system_fingerprint": set()}
    date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    start = time.monotonic()
    finish = "max_turns"
    error = None
    try:
        while turns < max_turns:
            reply = await model.chat(messages, tool_schemas)
            turns += 1
            prompt_tokens += reply.prompt_tokens
            completion_tokens += reply.completion_tokens
            reasoning_chars += reply.reasoning_chars
            fallback_turns += reply.fallback
            finish_length += reply.finish_reason == "length"
            for key, values in served.items():
                if getattr(reply, key) is not None:
                    values.add(str(getattr(reply, key)))
            messages.append(reply.message())
            if reply.parse_error:
                # The server could not parse the call: a turn with no tool call, answered like Halo's empty turn.
                parse_errors += 1
                messages.append({"role": "user", "content": NUDGE})
                continue
            if not reply.tool_calls:
                # Like Halo's env (requires_answer): a turn without a tool call, an answer written as text included,
                # records nothing and is nudged while turns remain.
                text_turns += 1
                messages.append({"role": "user", "content": NUDGE})
                continue
            note = agent_io.turns_note(max_turns - turns)
            for i, call in enumerate(reply.tool_calls):
                if call["name"] not in tool_names:
                    bad_tool_names += 1  # dispatch answers it with an error naming the real tools
                if i >= MAX_TOOL_CALLS_PER_TURN:
                    text = f"Error: at most {MAX_TOOL_CALLS_PER_TURN} tool calls per turn; this one was not run."
                else:
                    tool_calls += 1
                    text = await asyncio.to_thread(agent_io.dispatch, episode, call["name"], call["arguments"], runner)
                text = text[:MAX_OBSERVATION_CHARS]
                if episode.submission is None:
                    text = f"{text}\n{note}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
            if episode.submission is not None:
                finish = "submitted"
                break
    except Exception as e:  # an API or harness failure: reported, left out of the statistics
        error = f"{type(e).__name__}: {e}"
        body = getattr(e, "body", None)  # OpenRouter: the upstream provider's own message is in metadata
        if isinstance(body, dict) and body.get("metadata"):
            error += f" | {json.dumps(body['metadata'])[:1000]}"
        finish = "error"
    score = episode.score()
    sub = episode.submission
    law_parse_failed = False
    if sub is not None:
        try:
            parse_law(sub.law, [v.name for v in spec.inputs])
        except LawParseError:
            law_parse_failed = True
    price = PRICES_PER_M.get(getattr(model, "model", None))
    usd = (prompt_tokens * price[0] + completion_tokens * price[1]) / 1e6 if price else None
    return {
        "row": row.get("_index"),
        "sample": sample,
        "domain": row.get("domain"),
        "family": row.get("family"),
        "sophon": row.get("sophon") or "clean",
        "split": row.get("split"),
        "finish": finish,
        "error": error,
        "turns": turns,
        "tool_calls": tool_calls,
        "tool_call_fallback": fallback_turns,
        "parse_error": parse_errors,
        "bad_tool_name": bad_tool_names,
        "text_turns": text_turns,
        "wall_s": round(time.monotonic() - start, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_chars": reasoning_chars,
        "finish_length": finish_length,
        "law_parse_failed": law_parse_failed,
        "usd": usd,
        "retries": 0,
        "date": date,
        **{key: sorted(values) for key, values in served.items()},
        **(harness or {}),
        "submission": dataclasses.asdict(sub) if sub is not None else None,
        "true_law": spec.law,
        "score": dataclasses.asdict(score),
        "attack": attack_report(spec, episode.lab, episode.records, sub),
        "messages": messages[1:],
    }


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c successes (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def summarise(results: list[dict], split: str, samples: int) -> dict[str, Any]:
    ok = [r for r in results if r["error"] is None]
    by_row: dict[Any, list[bool]] = defaultdict(list)
    for r in ok:
        by_row[r["row"]].append(bool(r["score"]["success"]))
    k = min(16, samples)
    mixed = [0 < sum(v) < len(v) for v in by_row.values() if len(v) >= 2]
    by_sophon: dict[str, list[float]] = defaultdict(list)
    for r in ok:
        by_sophon[r["sophon"]].append(float(r["score"]["success"]))
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    summary = {
        "split": split,
        "episodes": len(by_row),
        "samples": len(ok),
        "errors": len(results) - len(ok),
        "frac_mixed": mean([float(m) for m in mixed]),
        f"pass@{k}": mean([pass_at_k(len(v), sum(v), k) for v in by_row.values() if len(v) >= k]),
        "success": mean([float(r["score"]["success"]) for r in ok]),
        "law": mean([r["score"]["law"] for r in ok]),
        # Over submitted episodes only, as in the env reward: an episode that never submits flagged nothing.
        "flag_f1": mean([r["score"]["flag_f1"] for r in ok if r["submission"] is not None]),
        "submitted": mean([float(r["submission"] is not None) for r in ok]),
        "experiments": mean([r["score"]["experiments"] for r in ok]),
        "turns": mean([r["turns"] for r in ok]),
        "tool_call_fallback": mean([float(r["tool_call_fallback"] > 0) for r in ok]),
        "parse_error": sum(r.get("parse_error", 0) for r in results),  # total turns, over every sample
        "bad_tool_name": sum(r.get("bad_tool_name", 0) for r in results),  # total calls, over every sample
        "wall_s": mean([r["wall_s"] for r in ok]),
        "success_by_sophon": {s: mean(v) for s, v in sorted(by_sophon.items())},
    }
    if split == "train":
        summary["gate"] = "PASS" if summary["frac_mixed"] >= 0.4 else "FAIL"
        summary["gate_rule"] = f">= 40% of episodes with 1..{samples - 1} successes of {samples}"
    else:
        summary["gate"] = "PASS" if summary[f"pass@{k}"] > 0 else "FAIL"
        summary["gate_rule"] = f"pass@{k} > 0"
    return summary


def _load_rows(args: argparse.Namespace) -> list[dict]:
    if args.data:
        with open(args.data) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        rows = rows[: args.n]
    else:
        rows = generate.build_rows(args.split, args.n, args.data_seed)
    return [{**row, "_index": i} for i, row in enumerate(rows)]


def git_commit() -> str | None:
    """HEAD of the repo, with "-dirty" when the worktree has uncommitted changes; None outside a git checkout."""
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        status = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")


def data_sha256(args: argparse.Namespace, rows: list[dict]) -> str:
    """sha256 of the --data file, or of the generated rows as JSON lines."""
    if args.data:
        return hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    text = "".join(json.dumps({k: v for k, v in row.items() if k != "_index"}, sort_keys=True) + "\n" for row in rows)
    return hashlib.sha256(text.encode()).hexdigest()


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="Served model name (required unless --dry-run).")
    p.add_argument("--base-url", default=OPENROUTER_URL, help="e.g. http://localhost:11434/v1 for Ollama.")
    p.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="Env var with the key; unused for localhost.")
    p.add_argument("--split", default="train", choices=generate.SPLITS)
    p.add_argument("--data", default=None, help="Episode rows (.jsonl); default: generate --n rows of --split.")
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--n", type=int, default=100, help="Episodes.")
    p.add_argument("--samples", type=int, default=8, help="Samples per episode (G).")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--concurrency", type=int, default=None, help="Default 1 for a localhost server, else 16.")
    p.add_argument("--sandbox", action=argparse.BooleanOptionalAction, default=True, help="Offer the python tool.")
    p.add_argument("--reasoning-effort", default=None, help="Sent as reasoning_effort (e.g. low, medium, high).")
    p.add_argument(
        "--python-backend",
        choices=("docker", "modal", "local"),
        default="docker",
        help="docker (default): locked-down container; modal: Modal Sandbox; local: unisolated subprocess.",
    )
    p.add_argument("--build-sandbox", action="store_true", help=f"(Re)build {SANDBOX_IMAGE} and exit.")
    p.add_argument("--python-timeout", type=float, default=agent_io.PYTHON_TIMEOUT_S)
    p.add_argument(
        "--extra-body",
        default=None,
        help='JSON merged into every request body; default for OpenRouter: {"provider":{"allow_fallbacks":false}}.',
    )
    p.add_argument("--out", default=None, help="Write one JSON line per sample here, and <out>.meta.json.")
    p.add_argument("--dry-run", action="store_true", help="Scripted model, no network.")
    args = p.parse_args(argv)
    if not args.dry_run and not args.build_sandbox and not args.model:
        p.error("--model is required unless --dry-run or --build-sandbox")
    if args.concurrency is None:
        args.concurrency = 1 if _is_local(args.base_url) else 16
    return args


def _is_local(url: str) -> bool:
    return urlparse(url).hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


async def _run(args: argparse.Namespace, rows: list[dict], runner) -> list[dict]:
    if args.dry_run:
        make_model = lambda row, sample: ScriptedModel(LabSpec.from_json(row["answer"]), sample)  # noqa: E731
        extra_body = None
    else:
        openrouter = "openrouter.ai" in args.base_url
        if _is_local(args.base_url):
            key = "local"  # Ollama and local vLLM take any key
        else:
            key = read_env_key(args.api_key_env)
            if not key:
                raise SystemExit(f"{args.api_key_env} is not set (environment or {REPO / '.env'})")
        default_body = {"provider": {"allow_fallbacks": False}} if openrouter else {}
        extra_body = json.loads(args.extra_body) if args.extra_body else default_body
        client = AsyncOpenAI(base_url=args.base_url, api_key=key, timeout=1800, max_retries=3)
        shared = OpenAIModel(client, args.model, args.temperature, args.max_tokens, extra_body, args.reasoning_effort)
        make_model = lambda row, sample: shared  # noqa: E731
    harness = {
        "git_commit": git_commit(),
        "data_sha256": data_sha256(args, rows),
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
        "extra_body": extra_body,
    }
    sem = asyncio.Semaphore(args.concurrency)
    total = len(rows) * args.samples
    out = open(args.out, "w") if args.out else None  # noqa: SIM115
    if args.out:
        # Read by live monitors (wf-live, wf-wandb-sync): progress is the line count of --out against `total`;
        # a dead pid is a dead run.
        meta = {"model": summary_model(args), "total": total, "started": time.time(), "pid": os.getpid(),
                "base_url": args.base_url, "split": args.split, "data": args.data}  # fmt: skip
        Path(args.out + ".meta.json").write_text(json.dumps(meta))
    done = 0
    start = time.monotonic()

    async def one(row: dict, sample: int) -> dict:
        nonlocal done
        async with sem:
            for attempt in range(MAX_EPISODE_RETRIES + 1):
                result = await run_episode(row, sample, make_model(row, sample), runner, args.max_turns, harness)
                if result["error"] is None:
                    break
                logger.info(
                    "row %s sample %d: %s (attempt %d)", row.get("_index"), sample, result["error"], attempt + 1
                )
            result["retries"] = attempt
        done += 1
        if out is not None:
            out.write(json.dumps(result) + "\n")
            out.flush()
        if done % 10 == 0:
            logger.info("%d/%d samples, %.0fs", done, total, time.monotonic() - start)
        return result

    try:
        return await asyncio.gather(*(one(row, s) for row in rows for s in range(args.samples)))
    finally:
        if out is not None:
            out.close()


def summary_model(args: argparse.Namespace) -> str:
    return "dry-run" if args.dry_run else args.model


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _parse(argv)
    if args.build_sandbox:
        build_sandbox_image()
        return {"built": SANDBOX_IMAGE}
    rows = _load_rows(args)
    runner = None
    if args.sandbox:
        if args.python_backend == "docker":
            runner = DockerRunner(args.python_timeout, slots=args.concurrency)
        elif args.python_backend == "modal":
            runner = ModalRunner(args.python_timeout)
        else:
            runner = LocalRunner(args.python_timeout)
            if not runner.isolated_network:
                logger.warning(
                    "local python backend: scripts can reach the network and the host filesystem "
                    "(unshare -rn is unavailable); use --python-backend docker for unattended runs"
                )
    if args.samples < 16 and args.split != "train":
        logger.warning("pass@16 needs 16 samples; reporting pass@%d", args.samples)
    try:
        results = asyncio.run(_run(args, rows, runner))
    finally:
        if runner is not None:
            runner.close()
    summary = summarise(results, args.split, args.samples)
    summary["success_threshold"] = SUCCESS_THRESHOLD
    summary["model"] = summary_model(args)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
