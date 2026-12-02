"""wallfacer/serve_flags.py: eval.py's model-name to `vllm serve` flags mapping (no server)."""

import os
import re
from pathlib import Path

import pytest

from wallfacer.serve_flags import QWEN36_TEMPLATE, SERVE_ENV, serve_flags

QWEN_XML = ["--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3"]
TRAINING_RENDER = ["--chat-template", str(QWEN36_TEMPLATE), "--moe-backend", "triton"]
HERMES = ["--tool-call-parser", "hermes", "--reasoning-parser", "qwen3"]
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "wallfacer-qwen36-35b-a3b.yaml"


@pytest.mark.parametrize(
    "model",
    [
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-35B-A3B",
        "qwen/qwen3.6-35b-a3b",
        "/outputs/runs/wallfacer-qwen36-35b-a3b-lora/checkpoint-45-merged",
        "checkpoints/qwen3_6-merged",
    ],
)
def test_qwen35_36_get_xml_parsers_and_training_render(model):
    assert serve_flags(model) == QWEN_XML + TRAINING_RENDER


def test_qwen38_xml_without_the_36_template():
    assert serve_flags("Qwen/Qwen3.8-Flash-Next") == QWEN_XML


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-30B-A3B"]
)
def test_generic_qwen3_is_hermes(model):
    assert serve_flags(model) == HERMES


def test_qwen3_coder():
    assert serve_flags("Qwen/Qwen3-Coder-30B-A3B-Instruct") == ["--tool-call-parser", "qwen3_xml"]


def test_gpt_oss():
    args = serve_flags("openai/gpt-oss-20b")
    assert args[args.index("--tool-call-parser") + 1] == "gpt_oss_text"


def test_unknown_family_refuses():
    with pytest.raises(SystemExit):
        serve_flags("meta-llama/Llama-3.1-8B-Instruct")


def test_template_is_the_repo_file_whatever_the_cwd(tmp_path):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        flags = serve_flags("Qwen/Qwen3.6-35B-A3B")
    finally:
        os.chdir(cwd)
    template = Path(flags[flags.index("--chat-template") + 1])
    assert template.is_absolute() and template.is_file()


def test_matches_the_training_config():
    """Same template as the config's chat_template, and every render-affecting flag of its header serve line."""
    text = CONFIG.read_text()
    chat_template = re.search(r"^chat_template:\s*(\S+)", text, re.M).group(1)
    assert QWEN36_TEMPLATE.as_posix().endswith(chat_template)
    header = " ".join(line.lstrip("# ") for line in text.splitlines() if line.startswith("#"))
    serve = header[header.index("vllm serve") :]
    flags = serve_flags("Qwen/Qwen3.6-35B-A3B")
    for flag in ("--tool-call-parser", "--reasoning-parser", "--moe-backend"):
        assert re.search(rf"{flag} (\S+)", serve).group(1) == flags[flags.index(flag) + 1]
    assert Path(re.search(r"--chat-template (\S+)", serve).group(1)).name == QWEN36_TEMPLATE.name
    assert "--max-model-len" not in serve and "default-chat-template-kwargs" not in serve
    assert not re.search(r"^reasoning_effort:", text, re.M)


def test_strict_tool_calling_off():
    assert SERVE_ENV == {"VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
