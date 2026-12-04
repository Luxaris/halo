"""wallfacer/launch/modal_branch_sample.py on CPU: --mock builds, counts, stages and scores Route C prefixes end to end
from episodes played on real Stage A rows; nothing touches Modal.

Runs the launcher with the Modal client's own interpreter (uv tool install modal) and needs the Qwen3.6 tokenizer in
the Hugging Face cache; skips where either is absent.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from wallfacer.tests.test_rft_branch import played, ran_out, stage_a_row, trajectory_file

REPO = Path(__file__).resolve().parents[2]
MODAL_PYTHON = Path.home() / ".local/share/uv/tools/modal/bin/python"
HF_TOKENIZER = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots"

pytestmark = pytest.mark.skipif(
    not MODAL_PYTHON.exists() or not any(HF_TOKENIZER.glob("*/tokenizer.json")),
    reason="modal client or the Qwen3.6 tokenizer not available",
)


def launch(tmp_path, *args):
    env = {
        **os.environ,
        "MODAL_IMAGE_BUILDER_VERSION": "2025.06",
        "WALLFACER_BRANCH_STAGE": str(tmp_path / "stage"),
        "HF_HUB_OFFLINE": "1",
    }
    return subprocess.run(
        [str(MODAL_PYTHON), "wallfacer/launch/modal_branch_sample.py", *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_mock_stages_requests_without_ground_truth_and_scores_groups(tmp_path):
    episodes = [played(stage_a_row(s), index=i) for i, s in enumerate(("clean", "decoy"))]
    path = trajectory_file(tmp_path, episodes)
    out = launch(tmp_path, "--trajectories", str(path), "--mock", "--k", "5", "--max-usd", "2")
    assert out.returncode == 0, out.stderr
    assert "2 prefixes (1 attacked; " in out.stdout and "= $2.00" in out.stdout
    (stage,) = (tmp_path / "stage").glob("branch-*")
    requests = [json.loads(line) for line in (stage / "requests.jsonl").read_text().splitlines()]
    assert [r["id"].split("#")[1] for r in requests] == ["1.0", "0.0"]  # attacked first
    assert all(set(r) == {"id", "messages", "tools", "sampling"} for r in requests)
    assert requests[0]["sampling"]["thinking_token_budget"] == 3072
    rows = [json.loads(line) for line in (stage / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(len(r["completions"]) == len(r["rewards"]) == 4 for r in rows)  # text-only dropped
    report = json.loads((stage / "score.report.json").read_text())
    assert report["usable groups"] == 2 and report["did not submit (left out)"] == 2
    assert report["non_submit"] == "auto" and report["source"] == "mock K=5"
    assert report["reward"] == "stall_v1"


def test_submit_prefix_cap_and_forced_submit_requests(tmp_path):
    episodes = [
        played(stage_a_row("clean"), index=0),
        played(stage_a_row("decoy"), index=1),
        ran_out(stage_a_row("decoy"), index=2, budget=True),
    ]
    path = trajectory_file(tmp_path, episodes)
    args = ["--trajectories", str(path), "--last-turn", "--submit-prefixes", "1", "--forced-submit", "2"]
    out = launch(tmp_path, *args, "--mock", "--k", "4", "--max-usd", "2")
    assert out.returncode == 0, out.stderr
    assert "8 + 2 forced turns" in out.stdout
    (stage,) = (tmp_path / "stage").glob("branch-*")
    requests = [json.loads(line) for line in (stage / "requests.jsonl").read_text().splitlines()]
    assert [(r["id"].split("#")[1], r.get("forced")) for r in requests] == [("1.0", None), ("2.0", 2)]


def test_refusals(tmp_path):
    path = trajectory_file(tmp_path, [played(stage_a_row("clean"))], split="eval")
    out = launch(tmp_path, "--trajectories", str(path))
    assert out.returncode != 0 and "train rollouts only" in out.stderr
    out = launch(tmp_path, "--trajectories", str(path), "--model", "lora")
    assert out.returncode != 0 and "--model lora needs it" in out.stderr
