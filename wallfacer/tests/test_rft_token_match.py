"""RFT Stage B token-match check (wallfacer/rft/token_match.py), offline with the cached Qwen3.6 tokenizer.

Needs Halo's SFT data path (transformers, trl, datasets), so it is skipped where that does not import, e.g. the plain
test env; the tokenizer tests also skip where the Qwen3.6 tokenizer files are not in the HF cache.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("halo.data.pipeline.text_rows")
pytest.importorskip("trl")

from wallfacer.rft import to_sft  # noqa: E402
from wallfacer.rft.token_match import CONFIG, check, drift_risks, load_run  # noqa: E402

SMOKE = (
    Path(__file__).resolve().parents[1] / "results/phase5/smoke-dev-1767810fcf40-1202-0250/seed0.trajectories.jsonl"
)
SNAPSHOTS = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots"


def test_drift_risks():
    call = {"function": {"name": "f", "arguments": json.dumps({"code": "\nx = 1\n", "n": 3, "s": "a\nb"})}}
    message = {"role": "assistant", "content": "Let me run it.", "tool_calls": [call], "reasoning_content": "ok\n"}
    assert drift_risks(message) == [
        "text beside a tool call",
        "string argument with edge whitespace (the call parser strips it)",
        "non-string argument (rendered as JSON)",
    ]
    assert drift_risks({"role": "assistant", "content": "x", "reasoning_content": "\n\nok\n\n"}) == [
        "reasoning whitespace the template trims"
    ]
    assert drift_risks({"role": "assistant", "content": " x"}) == ["no reasoning", "content whitespace"]


def _tokenizer_dir():
    found = sorted(SNAPSHOTS.glob("*/tokenizer.json"))
    if not found or not SMOKE.is_file():
        pytest.skip("Qwen3.6 tokenizer not cached or dev smoke trajectories absent")
    return found[-1].parent


def _trajectory(tmp_path, reasoning):
    """Two kept dev smoke episodes, with synthetic reasoning on every assistant turn when `reasoning` is set, and a
    Stage A row file naming their rows."""
    meta, episodes = to_sft.read_trajectories(SMOKE)
    kept = [ep for ep in episodes if to_sft.rejection(ep) is None][:2]
    if reasoning:
        for ep in kept:
            for m in ep["messages"]:
                if m["role"] == "assistant":
                    m["reasoning_content"] = "The data look exponential.\nFit A*exp(-k*t), then check residuals.\n"
    path = tmp_path / "traj.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [meta, *kept]))
    strata = tmp_path / "stageA.jsonl"
    rows = {
        ep["messages"][1]["content"]: {
            "prompt": ep["messages"][1]["content"],
            "domain": to_sft.domain(ep),
            "sophon": ep["info"]["slices"]["sophon"],
        }
        for ep in kept
    }
    strata.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    return path, strata


@pytest.fixture(scope="module")
def run():
    return load_run(CONFIG, str(_tokenizer_dir()))


def test_rows_hold_the_rollout_prompt(tmp_path, run):
    report, ok = check_report(tmp_path, run, reasoning=True)
    assert ok, report["failures"]
    rows = report["conversion"]["rows"]
    assert rows > 0 and report["row_tokens"]["rows"] == rows
    # The loss starts at the last turn's marker: the generation prompt is the only prompt-side text it trains.
    assert report["trained_prompt_side_tokens"] == {"<|im_start|>assistant\n<think>\n": rows}
    assert "sampled-token identity unproven" in report["note"]


def test_missing_reasoning_fails(tmp_path, run):
    report, ok = check_report(tmp_path, run, reasoning=False)
    assert not ok
    # An empty think block renders "<think>\n\n", which merges with the generation prompt's last token.
    assert set(report["failures"]) == {"prompt differs at its last token (merged across the turn boundary)"}


def check_report(tmp_path, run, *, reasoning):
    path, strata = _trajectory(tmp_path, reasoning)
    return check([path], [strata], run, tmp_path / "out", allow_missing_reasoning=not reasoning)


def test_config_parses_with_the_settings_8_6_names(run):
    args, sft, tokenizer, eos_ids = run
    assert (sft.learning_rate, sft.num_train_epochs, sft.packing) == (1e-4, 2.0, True)
    assert args.train_on_last_assistant_only and args.train_on_completions_only and not args.tree_packing
    assert sft.liger_kernel_config["fused_linear_cross_entropy"]
    assert tokenizer.convert_ids_to_tokens(sorted(eos_ids)) == ["<|im_end|>"]
