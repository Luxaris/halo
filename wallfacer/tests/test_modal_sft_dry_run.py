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


def grpo_rows(path, rewards_list):
    prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    rows = [
        {"prompt": prompt, "completions": [[{"role": "assistant", "content": str(r)}] for r in rewards],
         "rewards": rewards, "tools": json.dumps(TOOLS)}
        for rewards in rewards_list
    ]  # fmt: skip
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_offline_grpo_dry_run_plans_and_stages_groups(tmp_path):
    rows = grpo_rows(tmp_path / "rows.jsonl", [[1.0, 0.0, 0.5], [0.2, 0.2, 0.2]])
    out = launch(tmp_path, "--trainer", "offline-grpo", "--grpo-rows", str(rows), "--max-usd", "20")
    assert out.returncode == 0, out.stderr
    assert "wallfacer-qwen36-offline-grpo.yaml" in out.stdout
    assert "2 groups, 6 completions, 1 groups with a single reward (dropped)" in out.stdout
    assert "x 1 epochs" in out.stdout and "= $20.00" in out.stdout
    (staged,) = (tmp_path / "stage").glob("ogrpo-*/rows.jsonl")
    assert staged.read_text() == rows.read_text()


def test_offline_grpo_refuses_all_degenerate_groups_and_trajectories(tmp_path):
    rows = grpo_rows(tmp_path / "rows.jsonl", [[0.2, 0.2]])
    out = launch(tmp_path, "--trainer", "offline-grpo", "--grpo-rows", str(rows))
    assert out.returncode != 0 and "nothing to train" in out.stderr
    traj = trajectory(tmp_path / "t.jsonl", "train")
    out = launch(tmp_path, "--trainer", "offline-grpo", "--trajectories", str(traj))
    assert out.returncode != 0 and "takes --grpo-rows" in out.stderr


def test_given_advantage_rows_plan_under_offline_grpo_adv_only(tmp_path):
    rows = grpo_rows(tmp_path / "rows.jsonl", [[0.2], [0.2, 0.2], [1.0, 0.0]])
    lines = [json.loads(line) for line in rows.read_text().splitlines()]
    given = [{"advantages": [0.7], "group_size": 8}, {"advantages": [0.0, 0.0], "group_size": 8}, {"advantages": None, "group_size": None}]  # fmt: skip
    rows.write_text("".join(json.dumps({**r, **g}) + "\n" for r, g in zip(lines, given, strict=True)))
    out = launch(
        tmp_path, "--trainer", "offline-grpo-adv", "--grpo-rows", str(rows), "--lr", "2e-5", "--max-usd", "20"
    )
    assert out.returncode == 0, out.stderr
    assert "3 groups, 5 completions, 1 groups with a single reward (dropped)" in out.stdout
    (staged,) = (tmp_path / "stage").glob("wgrpo-*/rows.jsonl")
    assert staged.read_text() == rows.read_text()
    out = launch(tmp_path, "--trainer", "offline-grpo", "--grpo-rows", str(rows))
    assert out.returncode != 0 and "row with a message list" in out.stderr
