"""wallfacer/launch/modal_sft.py dry run: converts, plans and refuses non-train rollouts; never touches Modal.

Runs the launcher with the Modal client's own interpreter (uv tool install modal); skips where it is absent.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MODAL_PYTHON = Path.home() / ".local/share/uv/tools/modal/bin/python"
TOOLS = [{"type": "function", "function": {"name": "compute", "parameters": {"type": "object"}}}]

pytestmark = pytest.mark.skipif(not MODAL_PYTHON.exists(), reason="modal client not installed")


def trajectory(path, split):
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "reasoning_content": "Fit it.", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "compute", "arguments": "{}"}}
        ]},
        {"role": "tool", "content": "1", "tool_call_id": "c", "name": "compute"},
    ]  # fmt: skip
    episode = {
        "type": "episode", "index": 0, "group": "decay", "sample_index": 0, "reward": 1.0, "messages": msgs,
        "reasoning_effort": None, "generation_error": None,
        "info": {"slices": {"domain": "decay", "sophon": "clean"}, "wallfacer_score": {"success": True, "flag_f1": 1.0}},
    }  # fmt: skip
    meta = {"type": "meta", "split": split, "model": "Qwen/Qwen3.6-35B-A3B", "tools": TOOLS}
    path.write_text(json.dumps(meta) + "\n" + json.dumps(episode) + "\n")
    return path


def launch(tmp_path, *args):
    env = {**os.environ, "MODAL_IMAGE_BUILDER_VERSION": "2025.06", "WALLFACER_SFT_STAGE": str(tmp_path / "stage")}
    return subprocess.run(
        [str(MODAL_PYTHON), "wallfacer/launch/modal_sft.py", *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_dry_run_plans_and_stages_rows(tmp_path):
    strata = tmp_path / "stageA.jsonl"
    strata.write_text(json.dumps({"prompt": "task", "domain": "decay", "sophon": "fault_only"}) + "\n")
    traj = trajectory(tmp_path / "t.jsonl", "train")
    out = launch(tmp_path, "--trajectories", str(traj), "--rows", str(strata), "--max-usd", "3")
    assert out.returncode == 0, out.stderr
    assert "1 kept {'decay/fault_only': 1}" in out.stdout
    assert "1 turn rows (1 with reasoning)" in out.stdout
    assert "cost bound:" in out.stdout and "= $3.00" in out.stdout
    assert out.stdout.rstrip().endswith("dry run: pass --go to run on Modal")
    (rows,) = (tmp_path / "stage").glob("sft-*/rows.jsonl")
    assert json.loads(rows.read_text())["prompt"].startswith('[{"role": "system"')


def test_dev_rollouts_refused(tmp_path):
    out = launch(tmp_path, "--trajectories", str(trajectory(tmp_path / "t.jsonl", "dev")))
    assert out.returncode != 0 and "train rollouts only" in out.stderr
    assert not (tmp_path / "stage").exists()
