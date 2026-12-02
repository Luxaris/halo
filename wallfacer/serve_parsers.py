"""vLLM tool-call and reasoning parser flags per model family, for eval.py's local server (no heavy imports)."""

import re

# Sources (agent-docs/infrastructure/rollout-servers.md "Tool parsers
# are per family", agent-docs/models/gpt-oss.md, agent-docs/models/qwen3_5.md); the gpt-oss plugins ship in Halo's vLLM
# image under /opt. Regexes on the lowercased model id or path, tried in order, most specific first: Qwen3.5 / 3.6 /
# 3.8 and Qwen3-Coder write XML `<function=...>` calls that hermes does not parse, so they must never reach the generic
# Qwen3 rule. The version may be written "3.6", "3_6", "3-6" or "36" (checkpoint dirs such as wallfacer-qwen36-...);
# a digit followed by "b" is a size (Qwen3-8B), not a version.
_QWEN_XML = ["--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3"]
_PARSERS = (
    (
        r"gpt-oss",
        [
            "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py", "--tool-call-parser", "gpt_oss_text",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
        ],
    ),
    (r"qwen3[._-]?[5-9](?![\db])", _QWEN_XML),
    (r"qwen3-coder", ["--tool-call-parser", "qwen3_xml"]),
    (r"qwen3", ["--tool-call-parser", "hermes", "--reasoning-parser", "qwen3"]),
)  # fmt: skip


def parser_args(model: str) -> list[str]:
    """The `vllm serve` parser flags for a model id or checkpoint path; raises on a family without a known parser."""
    name = model.lower()
    for pattern, args in _PARSERS:
        if re.search(pattern, name):
            return list(args)
    raise SystemExit(f"no known vLLM tool/reasoning parser for {model!r}: serve it yourself and pass --base_url")
