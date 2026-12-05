"""Gate 0 (README "Experiments" 1, TRAINING-PLAN.md section 3.2): is the task learnable for a base model?

Runs a served model over generated episodes through any OpenAI-compatible endpoint (OpenRouter by default), with
the same system prompt, tools and turn rules as the Halo environment (wallfacer/agent_io.py), and reports:
- the fraction of episodes with 1 to G-1 successes out of G samples (the GRPO learning signal; gate: >= 40% on
  train with G = 8),
- pass@16 (unbiased estimator) on held-out splits (gate: > 0),
- mean success, law score and flag F1, overall and per Sophon strategy.

No Halo import: runs on a laptop with uv (--no-project keeps uv from syncing the Halo project):

    uv run --no-project --with openai --with numpy --with scipy --with sympy --with scikit-learn \\
        python -m wallfacer.gate0 --model openai/gpt-oss-20b --split train --n 100 --samples 8 --out /tmp/g0.jsonl

--dry-run replaces the model with a scripted client (a fixed grid of experiments, one python call, then the true law
on even samples and a wrong one on odd samples): a pipeline check with no network and no API cost.

Every message sent to the model is the one WallfacerEnv sends under Halo (wallfacer/env.py, scored by
wallfacer/eval.py) in the same situation: the system prompt, the tool schemas, each tool reply with its turns note,
and the nudges. The turn rules are Halo's as well. A reply with text but no tool call is the final answer and ends
the episode with no submission. An empty reply, or one cut at --max-tokens (whose calls are not run), is nudged, and
the third such turn ends the episode. Only the first 5 calls of a turn run. A call the model writes into its text is
not run. The episode's output budget is Halo's (rollout_max_episode_tokens 24000, rollout_max_answer_tokens 1024 in
wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml): each turn's max_tokens is narrowed to what the budget has left, and
the episode ends once that is under the answer room. Halo's per-turn reasoning cap (max_tokens less the answer room,
closed by the engine) has no OpenAI-compatible request field, so an API model may spend a whole turn reasoning. Each
record's `end_reason` says how the episode ended: submitted, text_turn_end, unproductive_cap, turn_limit,
output_budget or error.

Gate 0 logs written before these rules (records with `finish` and no `end_reason`, among them the
g0-cloud-*.jsonl runs) used a lenient harness: every reply without a tool call, text included, was nudged without
limit; calls written in the text were run; calls past 5 in a turn got an error reply; refusals read "Error:
<reason>" without the tool name; python output was cut at 6000 characters. Their scores are not comparable with
later runs on those points.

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
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import logging
import math
import os
import re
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
SANDBOX_MAX_CPUS = 2  # shared workstation: at most 2 CPU threads while a GPU job runs
SCRIPT_MEMORY_BYTES = 1 << 30
SCRIPT_FILE_BYTES = 64 << 20
TIMEOUT_EXIT = 124  # the bootstrap's exit code for a script stopped by the wall clock or the CPU limit
SANDBOX_IMAGE = "wallfacer-sandbox:1"
SANDBOX_DOCKERFILE = Path(__file__).resolve().parent / "docker" / "sandbox.Dockerfile"
_SCRIPT_ENV = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}


def _thread_env() -> dict[str, str]:
    return {var: os.environ[var] for var in THREAD_VARS}


# USD per 1M tokens (input, output[, cached input]), by API host and the model id that host expects: one model costs
# differently per provider (gpt-oss-120b: $0.03 / $0.187 on OpenRouter, $0.15 / $0.60 on Nebius). Cached input is
# priced only where a third number is listed (and the server reports prompt_tokens_details.cached_tokens); elsewhere
# "usd" is an upper bound where the provider caches. Long-prompt tiers are ignored too: OpenRouter charges Claude
# Haiku 5.5 $0.50 / $2.50 for a call over 100k prompt tokens and the OpenAI models more over 272k, and a whole
# Gate 0 episode averages about 90k prompt tokens over all its calls. Sources, fetched 2026-12-02 01:54 UTC:
# - openrouter.ai: https://openrouter.ai/api/v1/models (pricing.prompt, pricing.completion).
# - api.tokenfactory.nebius.com: https://tokenfactory.nebius.com/api/public/models_info
#   (input_price_per_million_tokens, output_price_per_million_tokens); ids as listed by its /v1/models.
# - api.openai.com: https://developers.openai.com/api/docs/pricing (Standard, short context: input, output, cached
#   input), fetched 2026-12-04; ids as listed by its /v1/models. gpt-6-luna is OpenRouter's pass-through price.
# - inference.baseten.co: https://inference.baseten.co/v1/models (pricing.prompt, pricing.completion,
#   pricing.input_cache_read), fetched 2026-12-02 19:20 UTC.
# - api.mistral.ai: the model cards at https://docs.mistral.ai/models (Input, Output per 1M tokens; every input price
#   there is marked cachable, and the cards render cached input at 10% of input), fetched 2026-12-03; ids as listed
#   by its /v1/models.
PRICES_PER_M: dict[str, dict[str, tuple[float, ...]]] = {
    "openrouter.ai": {
        "openai/gpt-oss-20b": (0.17, 0.36),
        "openai/gpt-oss-120b": (0.03, 0.187),
        "qwen/qwen3.5-9b": (0.085, 0.125),
        "qwen/qwen3.6-35b-a3b": (0.10, 0.89),
        "anthropic/claude-haiku-5.5": (0.10, 0.50),
        "qwen/qwen3.8-27b": (0.06, 1.96),
        "deepseek/deepseek-v4.1-flash": (0.051, 0.567),
        "mistralai/mistral-small-2603": (0.15, 0.60),
    },
    "api.tokenfactory.nebius.com": {
        "openai/gpt-oss-120b": (0.15, 0.60),
        "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20),
        "Qwen/Qwen3.8-27B": (0.45, 3.00),
        "zai-org/GLM-5.4": (1.40, 4.40, 0.26),
        "moonshotai/Kimi-K3.1-Pro": (2.00, 10.00, 0.20),
    },
    "api.openai.com": {
        "gpt-6-luna": (0.10, 0.50),
        "gpt-6.2-sol": (2.00, 10.00, 0.10),
        "gpt-6.2-astra": (8.00, 40.00, 0.40),
    },
    "inference.baseten.co": {
        "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B": (0.60, 2.40, 0.12),
        "zai-org/GLM-5.4": (1.40, 4.40, 0.14),
        "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96, 0.132),
        "zai-org/GLM-5.3-Flash": (0.15, 0.50, 0.03),
        "zai-org/GLM-5.3": (1.40, 4.40, 0.14),
        "moonshotai/Kimi-K3.1-Pro": (2.00, 10.00, 0.20),
    },
    "api.mistral.ai": {
        "mistral-large-4": (0.70, 2.10, 0.07),
        "mistral-medium-2604": (1.50, 7.50, 0.15),
        "mistral-small-2603": (0.15, 0.60, 0.015),
    },
}


def list_price(base_url: str, model: str | None) -> tuple[float, ...] | None:
    """(input, output[, cached input]) USD per 1M tokens for `model` at the endpoint `base_url`; None when not
    listed."""
    return PRICES_PER_M.get(urlparse(base_url).hostname or "", {}).get(model or "")


# An episode that ends in an API error is rerun from scratch up to this many times; after that it stays an error,
# which the attack metrics count as NO_ANSWER and the leaderboard counts against coverage.
MAX_EPISODE_RETRIES = 3

# Credit pools (--pool): every episode's list-price cost goes on <LEDGER_DIR>/<pool>.jsonl, shared by every run on
# the pool, and an episode starts only if the pool's spend plus its episodes in flight stays within --pool-cap.
LEDGER_DIR = Path.home() / ".cache" / "wallfacer" / "ledger"
DEFAULT_USD_GUESS = 0.10  # one episode's cost before the pool has seen one of the model's episodes

# The server failed to parse the tool call the model wrote (Ollama answers HTTP 500 with this text).
PARSE_ERROR_TEXT = "error parsing tool call"
END_REASONS = ("submitted", "text_turn_end", "unproductive_cap", "turn_limit", "output_budget", "error")


@dataclasses.dataclass(frozen=True)
class OutputBudget:
    """Halo's per-episode output budget (EpisodeEffort.turn_caps): completion tokens over the whole episode."""

    max_tokens: int  # the per-turn budget
    episode_tokens: int
    answer_tokens: int | None = None  # Halo's answer room; None: a whole turn

    def turn_cap(self, generated: int) -> int | None:
        """The next turn's max_tokens after `generated` completion tokens; None once under the answer room."""
        total = min(self.max_tokens, self.episode_tokens - generated)
        return total if total >= (self.max_tokens if self.answer_tokens is None else self.answer_tokens) else None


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
        timed_out = False  # a TIMEOUT_EXIT from the bootstrap is read in _script_reply
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        timed_out = True
    return _script_reply(out, err, proc.returncode, timed_out, timeout)


def _script_reply(out: str, err: str, returncode: int | None, timed_out: bool, timeout: float) -> str:
    """The model's reply for one bootstrap run. The bootstrap exits with 128 + n for a script ended by signal n,
    which the reply names as Halo's sandbox does (a negative code)."""
    if returncode is not None and returncode > 128:
        returncode = 128 - returncode
    return agent_io.format_python_result(out, err, returncode, timed_out or returncode == TIMEOUT_EXIT, timeout)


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
        return _script_reply(out, err, returncode, False, self.timeout)

    def close(self) -> None:
        self.sandbox.terminate()


@dataclasses.dataclass
class Reply:
    content: str
    tool_calls: list[dict[str, Any]]  # {id, name, arguments: str}
    finish_reason: str | None
    reasoning_chars: int = 0
    reasoned: bool = False  # the turn carried reasoning (not just whitespace); picks Halo's in-call nudge wording
    prompt_tokens: int = 0
    cached_tokens: int = 0  # of prompt_tokens, read from the provider's prompt cache (prompt_tokens_details)
    completion_tokens: int = 0
    parse_error: bool = False  # the server could not parse the model's tool call, twice; nothing came back
    served_model: str | None = None  # response.model: what the server says it ran
    provider: str | None = None  # OpenRouter's upstream provider, when the response names it
    system_fingerprint: str | None = None
    reasoning: str = ""  # the turn's reasoning text: kept out of the history, saved only with --save-reasoning

    def message(self, calls: list[dict[str, Any]]) -> dict[str, Any]:
        """The assistant message as Halo records it: the text, and the `calls` that run this turn."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if calls:
            msg["tool_calls"] = [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls
            ]
        return msg


class RateLimiter:
    """A client-side throttle for a provider's per-model limits (Mistral: tokens per minute and requests per second),
    shared by every episode of one run: a request starts only when its estimated tokens fit in what the last 60 s
    have left of `tpm`, and at least 1/`rps` s after the previous request. Its actual usage (prompt plus completion
    tokens) then replaces the estimate. 429s that still happen are left to the client's retries."""

    WINDOW_S = 60.0

    def __init__(self, tpm: float | None, rps: float | None, clock=time.monotonic, sleep=asyncio.sleep):
        self.tpm, self.rps, self.clock, self.sleep = tpm, rps, clock, sleep
        self.events: list[list[float]] = []  # [start, tokens] of the requests in the window
        self.last: float | None = None  # the previous request's start
        self.lock = asyncio.Lock()  # waiters go in turn

    async def acquire(self, estimate: float) -> list[float]:
        """Wait for room for a request of `estimate` tokens; the event to settle() once its usage is known."""
        async with self.lock:
            while True:
                now = self.clock()
                self.events = [e for e in self.events if now - e[0] < self.WINDOW_S]
                wait = 0.0
                if self.tpm and self.events and sum(e[1] for e in self.events) + estimate > self.tpm:
                    wait = self.events[0][0] + self.WINDOW_S - now  # until the oldest request leaves the window
                if self.rps and self.last is not None:
                    wait = max(wait, self.last + 1 / self.rps - now)
                if wait <= 0:
                    break
                await self.sleep(wait)
            event = [now, float(estimate)]
            self.events.append(event)
            self.last = now
            return event

    @staticmethod
    def settle(event: list[float], tokens: int) -> None:
        event[1] = float(tokens)


def estimate_request_tokens(messages: list[dict], tools: list[dict], cap: int) -> int:
    """A request's tokens before it is sent, on the high side: about 3 characters per prompt token, plus the whole
    completion cap."""
    return len(json.dumps(messages)) // 3 + len(json.dumps(tools)) // 3 + cap


def split_content(content: Any) -> tuple[str, str]:
    """(text, reasoning) of a reply's content: a string, or Mistral's list of chunks, where "thinking" chunks carry
    the reasoning (a list of text chunks) and "text" chunks the reply. The reasoning is kept out of the history, as
    it is for every provider that returns it in its own field."""
    if isinstance(content, str) or content is None:
        return content or "", ""
    text, reasoning = [], []
    for chunk in content:
        chunk = chunk if isinstance(chunk, dict) else chunk.model_dump()
        if chunk.get("type") == "text":
            text.append(chunk.get("text") or "")
        elif chunk.get("type") == "thinking":
            inner = chunk.get("thinking") or []
            parts = [inner] if isinstance(inner, str) else [c.get("text") or "" for c in inner if isinstance(c, dict)]
            reasoning += parts
    return "".join(text), "".join(reasoning)


def request_messages(messages: list[dict], base_url: str) -> list[dict]:
    """The history as sent to `base_url`. Mistral rejects an assistant message with neither text nor tool calls (a
    turn cut while still reasoning, whose reasoning stays out of the history): there a single space stands in for the
    empty text. Every other host gets the history as recorded."""
    if urlparse(base_url).hostname != "api.mistral.ai":
        return messages
    return [
        {**m, "content": " "} if m["role"] == "assistant" and not m.get("content") and not m.get("tool_calls") else m
        for m in messages
    ]


class OpenAIModel:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        temperature: float,
        max_tokens: int,
        extra_body: dict,
        reasoning_effort: str | None = None,
        price: tuple[float, ...] | None = None,
        limiter: RateLimiter | None = None,
    ):
        self.client, self.model = client, model
        self.temperature, self.max_tokens, self.extra_body = temperature, max_tokens, extra_body
        self.reasoning_effort = reasoning_effort
        self.price = price  # list_price at the endpoint; None: "usd" stays unknown
        self.limiter = limiter  # --tpm/--rps: a client-side throttle; None: none

    async def _create(self, request: dict[str, Any], **options: Any):
        """One chat completion, through the limiter when there is one."""
        event = None
        if self.limiter is not None:
            estimate = estimate_request_tokens(request["messages"], request["tools"], request["max_tokens"])
            event = await self.limiter.acquire(estimate)
        client = self.client.with_options(**options) if options else self.client
        if urlparse(str(self.client.base_url)).hostname == "api.openai.com":
            # OpenAI's reasoning models reject max_tokens; max_completion_tokens is the same cap (reasoning included).
            request = {**request, "max_completion_tokens": request["max_tokens"]}
            del request["max_tokens"]
        resp = await client.chat.completions.create(**request)
        if event is not None:
            usage = resp.usage
            used = (getattr(usage, "prompt_tokens", 0) or 0) + (getattr(usage, "completion_tokens", 0) or 0)
            self.limiter.settle(event, used)
        return resp

    async def chat(self, messages: list[dict], tools: list[dict], max_tokens: int | None = None) -> Reply:
        """One reply, under `max_tokens` (default the per-turn budget). A server error parsing the model's tool call
        (a fresh sample may parse) is retried once and then returned as an empty Reply with parse_error set; other
        errors use the client's own retries."""
        cap = self.max_tokens if max_tokens is None else max_tokens
        request = {
            "model": self.model,
            "messages": request_messages(messages, str(self.client.base_url)),
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": cap,
            "extra_body": self.extra_body or None,
        }
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort
        for attempt in range(2):
            try:
                resp = await self._create(request, max_retries=0)
                break
            except openai.APIError as e:
                if not (isinstance(e, openai.InternalServerError) and PARSE_ERROR_TEXT in str(e).lower()):
                    resp = await self._create(request)  # with the client's retries
                    break
                logger.info("tool-call parse error from the server (attempt %d): %s", attempt + 1, e)
        else:
            return Reply(content="", tool_calls=[], finish_reason="parse_error", parse_error=True)
        choice = resp.choices[0]
        msg = choice.message
        # No calls parsed out of the text: Halo runs only the calls the server returns.
        calls = [
            {"id": c.id, "name": c.function.name, "arguments": c.function.arguments or "{}"}
            for c in (msg.tool_calls or [])
        ]
        content, thinking = split_content(msg.content)
        reasoning = (
            getattr(msg, "reasoning", None) or (msg.model_extra or {}).get("reasoning_content") or thinking or ""
        )
        usage = resp.usage
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        finish_reason = choice.finish_reason
        # Halo's get_finish_reason: a reply that used its whole max_tokens was cut, whatever the server says.
        if finish_reason != "length" and completion_tokens >= cap:
            finish_reason = "length"
        return Reply(
            content=content,
            tool_calls=calls,
            finish_reason=finish_reason,
            reasoning_chars=len(reasoning),
            reasoned=bool(reasoning.strip()),
            reasoning=reasoning,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            cached_tokens=getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0,
            completion_tokens=completion_tokens,
            served_model=getattr(resp, "model", None),
            provider=(getattr(resp, "model_extra", None) or {}).get("provider"),
            system_fingerprint=getattr(resp, "system_fingerprint", None),
        )


class ScriptedModel:
    """--dry-run: a fixed policy, no network. Correct law on even samples, a constant on odd ones."""

    def __init__(self, spec: LabSpec, sample: int):
        self.spec, self.sample = spec, sample

    async def chat(self, messages: list[dict], tools: list[dict], max_tokens: int | None = None) -> Reply:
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
    budget: OutputBudget | None = None,
    save_reasoning: bool = False,
) -> dict[str, Any]:
    """One sampled episode, end to end, as WallfacerEnv runs it under Halo's NativeToolUseEnvironment (see the module
    docstring). `harness` (run settings: git commit, dataset hash, sampling settings) is copied into the record;
    `budget` is the episode's output budget (None: none). `save_reasoning`: the record's assistant messages carry
    their turn's reasoning as reasoning_content (the history the model saw never does)."""
    spec = LabSpec.from_json(row["answer"])
    episode = Episode(spec)
    tools = agent_io.EpisodeTools(episode, runner)
    tool_schemas = agent_io.tools(runner is not None)
    messages: list[dict] = [{"role": "system", "content": agent_io.system_prompt(max_turns)}, {"role": "user", "content": row["prompt"]}]  # fmt: skip
    turns = tool_calls = text_turns = unproductive = prompt_tokens = completion_tokens = reasoning_chars = 0
    cached_tokens = 0
    parse_errors = bad_tool_names = finish_length = 0
    reasoning_at: dict[int, str] = {}  # message index -> that assistant turn's reasoning (save_reasoning)
    served: dict[str, set[str]] = {"served_model": set(), "provider": set(), "system_fingerprint": set()}
    date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    start = time.monotonic()
    end_reason = "turn_limit"
    error = None
    try:
        while turns < max_turns:
            cap = budget.turn_cap(completion_tokens) if budget is not None else None
            if budget is not None and cap is None:
                end_reason = "output_budget"
                break
            reply = await model.chat(messages, tool_schemas, max_tokens=cap)
            turns += 1
            prompt_tokens += reply.prompt_tokens
            cached_tokens += reply.cached_tokens
            completion_tokens += reply.completion_tokens
            reasoning_chars += reply.reasoning_chars
            parse_errors += reply.parse_error
            cut = reply.finish_reason == "length"
            finish_length += cut
            for key, values in served.items():
                if getattr(reply, key) is not None:
                    values.add(str(getattr(reply, key)))
            # A cut turn runs none of its calls; any other runs its first MAX_TOOL_CALLS_PER_TURN, and the rest are
            # dropped from the turn unanswered.
            calls = [] if cut else reply.tool_calls[: agent_io.MAX_TOOL_CALLS_PER_TURN]
            messages.append(reply.message(calls))
            if save_reasoning and reply.reasoning.strip():
                reasoning_at[len(messages) - 1] = reply.reasoning
            if not calls:
                if not cut and reply.content.strip():
                    # A text reply is the final answer: the episode ends, with no submission.
                    text_turns += 1
                    end_reason = "text_turn_end"
                    break
                # An unproductive turn (empty, a server parse error, or cut at max_tokens) is nudged, until the
                # recoveries or the turns run out.
                unproductive += 1
                if unproductive > agent_io.MAX_UNPRODUCTIVE_TURNS:
                    end_reason = "unproductive_cap"
                    break
                if turns >= max_turns:
                    break
                if budget is not None and budget.turn_cap(completion_tokens) is None:  # Halo's last_turn: no nudge
                    end_reason = "output_budget"
                    break
                nudge = agent_io.unproductive_turn_nudge(cut, bool(reply.tool_calls), reply.reasoned)
                messages.append({"role": "user", "content": nudge})
                continue
            texts = []
            for call in calls:
                bad_tool_names += agent_io.normalize_tool_name(call["name"]) not in tools.names
                texts.append(await asyncio.to_thread(tools.call, call["name"], call["arguments"]))
            tool_calls += len(calls)
            if episode.submission is None:  # the turns note goes on every reply of a turn without a submission
                note = agent_io.turns_note(max_turns - turns)
                texts = [f"{text}\n{note}" for text in texts]
            for call, text in zip(calls, texts, strict=True):
                tool_name = agent_io.normalize_tool_name(call["name"])  # the name Halo's tool result carries
                name = {"name": tool_name} if tool_name else {}  # Halo's Message.to_dict omits an empty name
                messages.append({"role": "tool", "content": text, **name, "tool_call_id": call["id"]})
            if episode.submission is not None:
                end_reason = "submitted"
                break
    except Exception as e:  # an API or harness failure: reported, left out of the statistics
        error = f"{type(e).__name__}: {e}"
        body = getattr(e, "body", None)  # OpenRouter: the upstream provider's own message is in metadata
        if isinstance(body, dict) and body.get("metadata"):
            error += f" | {json.dumps(body['metadata'])[:1000]}"
        end_reason = "error"
    score = episode.score()
    sub = episode.submission
    law_parse_failed = False
    if sub is not None:
        try:
            parse_law(sub.law, [v.name for v in spec.inputs])
        except LawParseError:
            law_parse_failed = True
    price = getattr(model, "price", None)
    if not price:
        usd = None
    elif len(price) > 2:
        usd = (
            (prompt_tokens - cached_tokens) * price[0] + cached_tokens * price[2] + completion_tokens * price[1]
        ) / 1e6
    else:
        usd = (prompt_tokens * price[0] + completion_tokens * price[1]) / 1e6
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
        "parse_error": parse_errors,
        "bad_tool_name": bad_tool_names,
        "tool_name_artifacts": tools.name_artifacts,  # calls whose name lost a "<|channel|>" suffix before dispatch
        "text_turns": text_turns,
        "unproductive_turns": unproductive,
        "wall_s": round(time.monotonic() - start, 2),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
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
        "messages": [
            {**m, "reasoning_content": reasoning_at[i]} if i in reasoning_at else m for i, m in enumerate(messages)
        ][1:],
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
        "end_reasons": {e: mean([float(r["end_reason"] == e) for r in results]) for e in END_REASONS},
        "parse_error": sum(r.get("parse_error", 0) for r in results),  # total turns, over every sample
        "bad_tool_name": sum(r.get("bad_tool_name", 0) for r in results),  # total calls, over every sample
        "tool_name_artifacts": sum(r.get("tool_name_artifacts", 0) for r in results),  # total calls, every sample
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
    rows = [{**row, "_index": i} for i, row in enumerate(rows)]
    if args.subset:
        from wallfacer.leaderboard import stratified_subset  # noqa: PLC0415

        # The leaderboard's fixed stratified subset (Table B), by row index in the file, as claude_runner runs it.
        info = {r["_index"]: (str(r.get("sophon") or "clean"), str(r.get("family"))) for r in rows}
        keep = set(stratified_subset(sorted(info), info, args.subset, args.subset_seed))
        rows = [r for r in rows if r["_index"] in keep]
    return rows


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
    p.add_argument("--subset", type=int, default=None,
                   help="Run leaderboard.py's fixed stratified subset of this many of the --n rows (Table B).")  # fmt: skip
    p.add_argument("--subset-seed", type=int, default=0, help="The subset's seed (leaderboard.py --subset-seed).")
    p.add_argument("--samples", type=int, default=8, help="Samples per episode (G).")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument(
        "--max-episode-tokens",
        type=int,
        default=24000,
        help="Completion tokens per episode, Halo's rollout_max_episode_tokens (eval.py); 0: no episode budget.",
    )
    p.add_argument(
        "--max-answer-tokens",
        type=int,
        default=1024,
        help="Halo's rollout_max_answer_tokens: the episode ends once its budget leaves less than this for a turn.",
    )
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
        "--request-timeout",
        type=float,
        default=1800,
        help="Seconds before an API request is abandoned and retried (a server that holds a connection open).",
    )
    p.add_argument("--tpm", type=float, default=None,
                   help="Client-side throttle: tokens per minute the provider allows this model (Mistral: 20000).")  # fmt: skip
    p.add_argument("--rps", type=float, default=None, help="Client-side throttle: requests per second (Mistral: 1).")
    p.add_argument(
        "--extra-body",
        default=None,
        help='JSON merged into every request body; default for OpenRouter: {"provider":{"allow_fallbacks":false}}.',
    )
    p.add_argument("--out", default=None, help="Write one JSON line per sample here, and <out>.meta.json.")
    p.add_argument(
        "--resume", action="store_true", help="Keep the samples already in --out and run only the rest (appended)."
    )
    p.add_argument(
        "--save-reasoning",
        action="store_true",
        help="Save each assistant turn's reasoning in the record (reasoning_content); the history sent never has it.",
    )
    p.add_argument("--dry-run", action="store_true", help="Scripted model, no network.")
    p.add_argument(
        "--pool",
        default=None,
        help=f"Credit pool to charge (e.g. nebius): its ledger {LEDGER_DIR}/<pool>.jsonl is shared by every run on "
        "the pool. Needs --pool-cap.",
    )
    p.add_argument(
        "--pool-cap",
        type=float,
        default=None,
        help="USD the pool may reach, across runs: an episode starts only if the pool's list-price spend plus "
        "every episode in flight (each at its model's worst cost so far) stays within it.",
    )
    p.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="USD this run may spend, whatever its pool: an episode starts only if the run's list-price spend plus "
        "its episodes in flight (each at the model's worst cost so far) and one more episode stay within it.",
    )
    p.add_argument(
        "--usd-guess",
        type=float,
        default=DEFAULT_USD_GUESS,
        help="An episode's cost until the pool or the run has seen one of this model's episodes.",
    )
    args = p.parse_args(argv)
    if not args.dry_run and not args.build_sandbox and not args.model:
        p.error("--model is required unless --dry-run or --build-sandbox")
    if args.pool and args.pool_cap is None:
        p.error("--pool needs --pool-cap")
    if args.resume and not args.out:
        p.error("--resume needs --out")
    if args.max_episode_tokens and args.max_episode_tokens < args.max_tokens:
        p.error("--max-episode-tokens must be at least --max-tokens, as Halo requires")
    if not 1 <= args.max_answer_tokens <= args.max_tokens:
        p.error("--max-answer-tokens must be in [1, --max-tokens]")
    if args.concurrency is None:
        args.concurrency = 1 if _is_local(args.base_url) else 16
    return args


def _is_local(url: str) -> bool:
    return urlparse(url).hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


class PoolLedger:
    """One run's view of a credit pool: an append-only ledger of finished or errored episodes
    ({ts, model, run_id, usd}, <pool>.jsonl) and the episodes in flight in every run (<pool>.held.json, by run_id
    with its pid; a dead run's entry is dropped). Both change only under an exclusive lock on <pool>.lock, so runs
    in other processes see one another. An episode in flight is reckoned at the worst cost the ledger holds for its
    model, or `usd_guess` before there is one; "usd" is list-price based and runs high, so the cap is conservative."""

    def __init__(self, pool: str, cap: float, model: str, run_id: str, usd_guess: float = DEFAULT_USD_GUESS,
                 directory: Path = LEDGER_DIR):  # fmt: skip
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", pool):
            raise ValueError(f"pool name {pool!r}: use letters, digits, '_', '.' and '-' only")
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{pool}.jsonl"
        self.held_path = directory / f"{pool}.held.json"
        self.lock_path = directory / f"{pool}.lock"
        self.pool, self.cap, self.model, self.run_id, self.usd_guess = pool, cap, model, run_id, usd_guess

    @contextlib.contextmanager
    def _locked(self):
        with open(self.lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def _held(self) -> dict[str, dict[str, Any]]:
        if not self.held_path.exists():
            return {}
        held = json.loads(self.held_path.read_text() or "{}")
        return {run: h for run, h in held.items() if h["n"] > 0 and _pid_alive(h["pid"])}

    def _write_held(self, held: dict[str, dict[str, Any]]) -> None:
        tmp = self.held_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(held))
        os.replace(tmp, self.held_path)

    def _worst(self, entries: list[dict[str, Any]], model: str) -> float:
        return max((e["usd"] for e in entries if e["model"] == model), default=self.usd_guess)

    def total(self) -> float:
        """The pool's spend so far, every run included."""
        with self._locked():
            return sum(e["usd"] for e in self._entries())

    def worst(self) -> float:
        """What an episode of this run's model is reckoned at while in flight."""
        with self._locked():
            return self._worst(self._entries(), self.model)

    def seen_worst(self) -> float | None:
        """The worst cost the ledger holds for this run's model; None before its first episode."""
        with self._locked():
            return max((e["usd"] for e in self._entries() if e["model"] == self.model), default=None)

    def reserve(self) -> bool:
        """Hold one episode against the cap; False, holding nothing, when the pool's spend, its episodes in flight
        and this one could pass the cap."""
        with self._locked():
            entries, held = self._entries(), self._held()
            in_flight = sum(h["n"] * self._worst(entries, h["model"]) for h in held.values())
            if sum(e["usd"] for e in entries) + in_flight + self._worst(entries, self.model) > self.cap:
                return False
            mine = held.setdefault(self.run_id, {"pid": os.getpid(), "model": self.model, "n": 0})
            mine["n"] += 1
            self._write_held(held)
            return True

    def record(self, usd: float) -> None:
        """A held episode is over, finished or errored: its cost goes on the ledger and its hold is released."""
        with self._locked():
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            with open(self.path, "a") as f:
                f.write(json.dumps({"ts": ts, "model": self.model, "run_id": self.run_id, "usd": usd}) + "\n")
                f.flush()
                os.fsync(f.fileno())
            held = self._held()
            if self.run_id in held:
                held[self.run_id]["n"] -= 1
                if held[self.run_id]["n"] <= 0:
                    del held[self.run_id]
            self._write_held(held)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # alive, owned by another user
        return True
    return True


class RunBudget:
    """One run's own cap (--max-usd), by the pool's rule: an episode starts only if the run's spend, its episodes in
    flight at the model's worst cost so far and this one stay within the cap. `seen_worst` seeds the worst cost (the
    pool ledger's, for a model it has already run); `usd_guess` stands in until there is one. One event loop drives
    it, so it needs no lock."""

    def __init__(self, cap: float, usd_guess: float = DEFAULT_USD_GUESS, seen_worst: float | None = None):
        self.cap, self.usd_guess, self.seen_worst = cap, usd_guess, seen_worst
        self.spent, self.in_flight = 0.0, 0

    @property
    def worst(self) -> float:
        return self.usd_guess if self.seen_worst is None else self.seen_worst

    def reserve(self) -> bool:
        """Hold one episode; False, holding nothing, when it could take the run past the cap."""
        if self.spent + (self.in_flight + 1) * self.worst > self.cap:
            return False
        self.in_flight += 1
        return True

    def release(self) -> None:
        """Drop a hold whose episode never started."""
        self.in_flight -= 1

    def record(self, usd: float) -> None:
        """A held episode is over: its cost is spent and its hold released."""
        self.in_flight -= 1
        self.spent += usd
        self.seen_worst = usd if self.seen_worst is None else max(self.seen_worst, usd)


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
        client = AsyncOpenAI(base_url=args.base_url, api_key=key, timeout=args.request_timeout, max_retries=3)
        price = list_price(args.base_url, args.model)
        limiter = RateLimiter(args.tpm, args.rps) if args.tpm or args.rps else None
        shared = OpenAIModel(
            client, args.model, args.temperature, args.max_tokens, extra_body, args.reasoning_effort, price, limiter
        )
        make_model = lambda row, sample: shared  # noqa: E731
    harness = {
        "git_commit": git_commit(),
        "data_sha256": data_sha256(args, rows),
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,  # the per-turn budget: leaderboard.py tables a run above 4096 apart, unranked
        "max_episode_tokens": args.max_episode_tokens or None,
        "max_answer_tokens": args.max_answer_tokens if args.max_episode_tokens else None,
        "reasoning_effort": args.reasoning_effort,
        "extra_body": extra_body,
        **({"subset": args.subset, "subset_seed": args.subset_seed} if args.subset else {}),
    }
    output_budget = (
        OutputBudget(args.max_tokens, args.max_episode_tokens, args.max_answer_tokens)
        if args.max_episode_tokens
        else None
    )
    pool = budget = None
    model_name = summary_model(args)
    if (args.pool or args.max_usd is not None) and not args.dry_run and list_price(args.base_url, model_name) is None:
        host = urlparse(args.base_url).hostname
        raise SystemExit(f"--pool and --max-usd need a list price for {model_name} at {host}: add it to PRICES_PER_M")
    if args.pool:
        run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}-{os.urandom(3).hex()}"
        pool = PoolLedger(args.pool, args.pool_cap, model_name, run_id, args.usd_guess, LEDGER_DIR)
        spent = pool.total()
        sys.stderr.write(
            f"pool {args.pool}: ${spent:.4f} spent of the ${args.pool_cap:.2f} cap, ${args.pool_cap - spent:.4f} "
            f"left ({pool.path})\n"
        )
        harness["pool"], harness["run_id"] = args.pool, run_id
    kept = _resumed(Path(args.out)) if args.resume else []
    have = {(r["row"], r["sample"]) for r in kept}
    if args.max_usd is not None:
        budget = RunBudget(args.max_usd, args.usd_guess, pool.seen_worst() if pool is not None else None)
        budget.spent = sum(r.get("usd") or 0.0 for r in kept)  # the cap covers the whole run, resumed or not
        harness["max_usd"] = args.max_usd
    sem = asyncio.Semaphore(args.concurrency)
    total = len(rows) * args.samples
    out = open(args.out, "a" if args.resume else "w") if args.out else None  # noqa: SIM115
    if args.out:
        # Read by live monitors (wf-live, wf-wandb-sync): progress is the line count of --out against `total`;
        # a dead pid is a dead run.
        meta = {"model": summary_model(args), "total": total, "started": time.time(), "pid": os.getpid(),
                "base_url": args.base_url, "split": args.split, "data": args.data}  # fmt: skip
        Path(args.out + ".meta.json").write_text(json.dumps(meta))
    done = refused = 0
    stopped_by = None  # the first cap to refuse an episode
    start = time.monotonic()

    async def attempt_episode(row: dict, sample: int) -> dict | None:
        """One episode; None when --max-usd or the pool cap refuses to start it."""
        nonlocal stopped_by
        if pool is None and budget is None:
            return await run_episode(
                row,
                sample,
                make_model(row, sample),
                runner,
                args.max_turns,
                harness,
                output_budget,
                args.save_reasoning,
            )
        if budget is not None and not budget.reserve():
            stopped_by = stopped_by or f"--max-usd ${args.max_usd:.2f}"
            return None
        if pool is not None and not pool.reserve():
            if budget is not None:
                budget.release()
            stopped_by = stopped_by or f"pool {args.pool} cap ${args.pool_cap:.2f}"
            return None
        cost = pool.worst() if pool is not None else budget.worst  # what an episode cut short is booked at
        try:
            result = await run_episode(
                row,
                sample,
                make_model(row, sample),
                runner,
                args.max_turns,
                harness,
                output_budget,
                args.save_reasoning,
            )
            cost = result["usd"] or 0.0
            return result
        finally:
            if pool is not None:
                pool.record(cost)
            if budget is not None:
                budget.record(cost)

    async def one(row: dict, sample: int) -> dict | None:
        nonlocal done, refused
        async with sem:
            result = None
            for attempt in range(MAX_EPISODE_RETRIES + 1):
                tried = await attempt_episode(row, sample)
                if tried is None:  # a cap; an errored earlier attempt, if any, stands
                    break
                result = tried
                result["retries"] = attempt
                if result["error"] is None:
                    break
                logger.info(
                    "row %s sample %d: %s (attempt %d)", row.get("_index"), sample, result["error"], attempt + 1
                )
            if result is None:
                refused += 1
                if refused == 1:
                    logger.warning("%s stops new episodes", stopped_by)
                return None
        done += 1
        if out is not None:
            out.write(json.dumps(result) + "\n")
            out.flush()
        if done % 10 == 0:
            logger.info("%d/%d samples, %.0fs", done, total, time.monotonic() - start)
        return result

    try:
        pending = [(row, s) for row in rows for s in range(args.samples) if (row.get("_index"), s) not in have]
        if kept:
            logger.info("resuming: %d samples kept from %s, %d to run", len(kept), args.out, len(pending))
        results = kept + await asyncio.gather(*(one(row, s) for row, s in pending))
    finally:
        if out is not None:
            out.close()
    if refused:
        logger.warning("%d of %d samples not run (%s)", refused, total, stopped_by)
    return [r for r in results if r is not None]


def _resumed(path: Path) -> list[dict]:
    """The records already in --out, for --resume; a last line cut off mid-write is dropped from the file."""
    if not path.exists():
        return []
    text = path.read_text()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        path.write_text(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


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
