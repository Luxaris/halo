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
"""

import re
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
