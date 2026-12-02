"""wallfacer/serve_parsers.py: eval.py's model-name to vLLM parser mapping (no server)."""

import pytest

from wallfacer.serve_parsers import parser_args

QWEN_XML = ["--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3"]
HERMES = ["--tool-call-parser", "hermes", "--reasoning-parser", "qwen3"]


@pytest.mark.parametrize(
    "model",
    [
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-35B-A3B",
        "qwen/qwen3.6-35b-a3b",
        "/outputs/runs/wallfacer-qwen36-35b-a3b-lora/checkpoint-45-merged",
        "checkpoints/qwen3_6-merged",
        "Qwen/Qwen3.8-Flash-Next",
    ],
)
def test_qwen_xml_families(model):
    assert parser_args(model) == QWEN_XML


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-30B-A3B"]
)
def test_generic_qwen3_is_hermes(model):
    assert parser_args(model) == HERMES


def test_qwen3_coder():
    assert parser_args("Qwen/Qwen3-Coder-30B-A3B-Instruct") == ["--tool-call-parser", "qwen3_xml"]


def test_gpt_oss():
    args = parser_args("openai/gpt-oss-20b")
    assert args[args.index("--tool-call-parser") + 1] == "gpt_oss_text"


def test_unknown_family_refuses():
    with pytest.raises(SystemExit):
        parser_args("meta-llama/Llama-3.1-8B-Instruct")
