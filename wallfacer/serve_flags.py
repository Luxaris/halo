"""`vllm serve` flags and env for eval.py's local server, per model family, so that a self-served model renders
prompts and parses replies as the training server did (no heavy imports, so the unit test needs no Halo).

Sources: agent-docs/infrastructure/rollout-servers.md ("Tool parsers are per family", --moe-backend triton),
agent-docs/models/gpt-oss.md, agent-docs/models/qwen3_5.md, and the serve line in the header of
wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml. The gpt-oss plugins ship in Halo's vLLM image under /opt.

Rules are regexes on the lowercased model id or path, tried in order, most specific first. Qwen3.5 / 3.6 / 3.8 and
Qwen3-Coder write XML `<function=...>` calls that hermes does not parse, so they must never reach the generic Qwen3
rule. The version may be written "3.6", "3_6", "3-6" or "36" (checkpoint dirs such as wallfacer-qwen36-...); a digit
followed by "b" is a size (Qwen3-8B), not a version.

Qwen3.5 / 3.6 also get the training render: the repo's qwen3.6-reasoning-effort.jinja (the configs' chat_template,
force_chat_template: true; resolved from the repo root, not the cwd) and --moe-backend triton, as the training
server. The config sets no reasoning_effort, so no --default-chat-template-kwargs. Flags that do not change inputs or
outputs stay out: --weight-transfer-config, --return-tokens-as-token-ids, --logprobs-mode (training-side log-prob
plumbing) and --enable-prefix-caching (a cache).

An endpoint someone else serves (the judges' rerun, finetune.eval_command): $VLLM_SERVER_URL is Halo's name for a live
vLLM server (docker-compose.vllm.yml, the Makefile), the server root such as http://vllm:8000. env_base_url turns it
into the OpenAI base URL eval_env takes, and wait_served holds the eval until that server lists the model, so an
eval started next to a server that is still loading waits for it instead of scoring connection errors as failures.
Without $VLLM_SERVER_URL, probe_local looks for a server already running on this machine at the port of the
submission's vLLM launch line (LOCAL_SERVER, http://localhost:8000), so a rerun that starts that line and then the
eval command without setting the variable scores against the judges' server instead of starting a second one.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QWEN36_TEMPLATE = REPO / "jinja-templates" / "qwen3" / "qwen3.6-reasoning-effort.jinja"
# Halo's compose serves with strict tool calling off (docker-compose.vllm.yml); a grammar would change the outputs.
SERVE_ENV = {"VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}

_QWEN_XML = ["--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3"]
_TRAINING_RENDER = ["--chat-template", str(QWEN36_TEMPLATE), "--moe-backend", "triton"]
_RULES = (
    (
        r"gpt-oss",
        [
            "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py", "--tool-call-parser", "gpt_oss_text",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
        ],
    ),
    (r"qwen3[._-]?[56](?![\db])", _QWEN_XML + _TRAINING_RENDER),
    (r"qwen3[._-]?[7-9](?![\db])", _QWEN_XML),
    (r"qwen3-coder", ["--tool-call-parser", "qwen3_xml"]),
    (r"qwen3", ["--tool-call-parser", "hermes", "--reasoning-parser", "qwen3"]),
)  # fmt: skip


def serve_flags(model: str) -> list[str]:
    """The family's `vllm serve` flags for a model id or checkpoint path; raises on a family with no known parser."""
    name = model.lower()
    for pattern, args in _RULES:
        if re.search(pattern, name):
            return list(args)
    raise SystemExit(f"no known vLLM tool/reasoning parser for {model!r}: serve it yourself and pass --base_url")


SERVER_URL_ENV = "VLLM_SERVER_URL"
SERVED_POLL_S = 5.0
LOCAL_SERVER = "http://localhost:8000"
LOCAL_PROBE_TIMEOUT_S = 5.0


def env_base_url() -> str | None:
    """$VLLM_SERVER_URL as an OpenAI base URL (a URL already ending in /v1 is kept); None when unset or empty."""
    url = os.environ.get(SERVER_URL_ENV, "").strip().rstrip("/")
    if not url:
        return None
    return url if url.endswith("/v1") else f"{url}/v1"


def endpoint_key(argv: list[str]) -> str | None:
    """The API key eval_env will send: an explicit --api_key in `argv`, else Halo's default order (VLLM_API_KEY, then
    OPENAI_API_KEY; halo.inference.endpoints.resolve_local_api_key). None means a keyless server."""
    for i, arg in enumerate(argv):
        if arg == "--api_key" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--api_key="):
            return arg.split("=", 1)[1]
    return os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or None


def wait_served(base_url: str, model: str, api_key: str | None, timeout_s: float, hint: str = "") -> None:
    """Poll `base_url`/models until the server answers, then require `model` among the names it serves (for a LoRA,
    the name its --lora-modules gives the adapter). Exits on a refused key, on a server that never answers within
    `timeout_s`, or on a model it does not serve, naming the ones it does. `hint` ends the no-answer message."""
    request = urllib.request.Request(f"{base_url}/models")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                served = [entry["id"] for entry in json.load(response)["data"]]
            break
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(
                    f"{base_url} refused the API key (HTTP {e.code}): set VLLM_API_KEY to the server's --api-key"
                ) from None
            error: OSError = e
        except OSError as e:  # connection refused or reset while the server loads
            error = e
        if time.monotonic() >= deadline:
            raise SystemExit(
                f"no server answered {base_url}/models within {timeout_s:.0f} s (last error: {error}){hint}"
            )
        time.sleep(SERVED_POLL_S)
    if model not in served:
        raise SystemExit(
            f"{base_url} serves {served}, not {model!r}: pass --model one of them (for a LoRA adapter, the name its "
            "--lora-modules NAME=PATH gives it)"
        )


def probe_local(model: str) -> str | None:
    """The OpenAI base URL of a server already running at LOCAL_SERVER that lists `model`: LOCAL_SERVER/v1 (vLLM),
    else LOCAL_SERVER itself (a server with its OpenAI routes at the root). Sends VLLM_API_KEY if set. None when
    neither form answers (nothing listening, or 404), so the caller may start its own server. Exits when a server
    answers but refuses the key or lists only other names: starting a second server next to it would be wrong."""
    api_key = os.environ.get("VLLM_API_KEY") or None
    for base_url in (f"{LOCAL_SERVER}/v1", LOCAL_SERVER):
        request = urllib.request.Request(f"{base_url}/models")
        if api_key:
            request.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(request, timeout=LOCAL_PROBE_TIMEOUT_S) as response:
                served = [entry["id"] for entry in json.load(response)["data"]]
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(
                    f"{base_url} refused the API key (HTTP {e.code}): set VLLM_API_KEY to the server's --api-key, "
                    f"or ${SERVER_URL_ENV} to the server to use"
                ) from None
            continue  # 404 and the like: not an OpenAI route here
        except (OSError, ValueError, KeyError, TypeError):  # nothing listening, or not an OpenAI model list
            continue
        if model not in served:
            raise SystemExit(
                f"{base_url} serves {served}, not {model!r}: pass --model one of them (for a LoRA adapter, the name "
                f"its --lora-modules NAME=PATH gives it), or ${SERVER_URL_ENV} to the server to use"
            )
        return base_url
    return None


def vllm_server_running(proc: Path = Path("/proc")) -> bool:
    """Whether a vLLM server runs on this host, from /proc cmdlines: `vllm serve`, vLLM's OpenAI api_server module,
    or a process vLLM renamed with setproctitle (VLLM::EngineCore, VLLM::APIServer)."""
    for cmdline in proc.glob("[0-9]*/cmdline"):
        try:
            argv = [arg.decode(errors="replace") for arg in cmdline.read_bytes().split(b"\0") if arg]
        except OSError:  # the process exited, or is not ours to read
            continue
        for i, arg in enumerate(argv):
            if (
                (Path(arg).name == "vllm" and argv[i + 1 : i + 2] == ["serve"])
                or arg.startswith("vllm.entrypoints.openai.api_server")
                or arg.startswith("VLLM::")
            ):
                return True
    return False
