"""wallfacer/launch/hfjobs_routec.py and hfjobs_remote.py without Hugging Face: job specs, timeouts, refusals, and
parity of the remote helpers with the Modal launchers they copy. Nothing is uploaded or submitted.

The parity test imports modal_branch_sample.py with the Modal client's own interpreter (uv tool install modal) and
skips where it is absent.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MODAL_PYTHON = Path.home() / ".local/share/uv/tools/modal/bin/python"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "wallfacer" / "launch" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


hf = _load("hfjobs_routec")
remote = _load("hfjobs_remote")


def _rows(path: Path, rewards: list[list[float]]) -> Path:
    groups = [
        {
            "prompt": [{"role": "user", "content": "q"}],
            "completions": [[{"role": "assistant", "content": str(r)}] for r in rs],
            "rewards": rs,
            "tools": "[]",
        }
        for rs in rewards
    ]
    path.write_text("".join(json.dumps(g) + "\n" for g in groups))
    return path


def test_timeout_bounds_the_stage_bill_and_deadline_leaves_pull_and_upload():
    assert hf.timeout_for(5.0, ["h200", "cpu-xl"]) == 3000  # both jobs run at once: $5 / $6/h
    assert hf.timeout_for(8.0, ["h200"]) == 5760
    assert hf.deadline_for(3000, hf.HALO_IMAGE) == 3000 - hf.PULL_ALLOWANCE_S[hf.HALO_IMAGE] - hf.UPLOAD_GRACE_S


def test_train_spec_ships_only_rows_config_and_template(tmp_path):
    args = hf.parse(
        ["train", "--grpo-rows", str(_rows(tmp_path / "rows.jsonl", [[0.0, 1.0], [1.0, 1.0]])), "--max-usd", "9"]
    )
    plan = hf.plan_train(args, "ogrpo-x-0101-0000", "x")
    assert set(plan.inputs) == {"hfjobs_remote.py", "job.json", "rows.jsonl", "config.yaml", "template.jinja"}
    assert plan.local["report"]["degenerate_groups"] == 1
    (spec,) = plan.specs
    assert spec.flavor == "h200" and spec.image == hf.HALO_IMAGE and "@sha256:" in spec.image
    assert spec.timeout_s == hf.timeout_for(9.0, ["h200"])
    assert spec.env["WF_DEADLINE_S"] == str(hf.deadline_for(spec.timeout_s, hf.HALO_IMAGE))
    assert spec.env["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
    job = json.loads(plan.inputs["job.json"])
    assert job["adapter_repo"] == hf.ADAPTER_REPO and job["output_dir"] == hf.GRPO_OUTPUT_DIR
    argv = spec.argv()
    assert argv[argv.index("--timeout") + 1] == f"{spec.timeout_s}s"
    assert argv[-5:] == [hf.HALO_IMAGE, "python3", "-c", hf.BOOTSTRAP, "train"]
    assert "-v" not in argv and "--volume" not in argv  # outputs leave by upload_folder, never a mounted bucket


def test_train_refuses_rows_without_a_reward_spread(tmp_path):
    args = hf.parse(["train", "--grpo-rows", str(_rows(tmp_path / "rows.jsonl", [[1.0, 1.0]]))])
    with pytest.raises(SystemExit, match="nothing to train"):
        hf.plan_train(args, "ogrpo-x", "x")


def test_eval_jobs_share_a_network_group_and_secrets_are_names_only():
    server = hf.JobSpec(
        "serve", hf.VLLM_IMAGE, "h200", 3000, {"WF_REPO": hf.RUNS_REPO}, secrets=("HF_TOKEN", "VLLM_API_KEY"),
        labels={"routec": "lora-dev-x"}, network_group="lora-dev-x", network_alias="vllm",
    )  # fmt: skip
    argv = server.argv()
    assert argv[argv.index("--network-group") + 1] == "lora-dev-x"
    assert argv[argv.index("--network-alias") + 1] == "vllm"
    secrets = [argv[i + 1] for i, a in enumerate(argv) if a == "--secrets"]
    assert secrets == ["HF_TOKEN", "VLLM_API_KEY"]  # values come from the submitting env, never argv
    assert not any("=" in s for s in secrets)


def test_refusals():
    with pytest.raises(SystemExit):
        hf.parse(["eval", "--split", "train"])  # the train split is never evaluated here
    with pytest.raises(SystemExit):
        hf.parse(["eval", "--model", "lora"])  # needs --adapter-dir
    with pytest.raises(SystemExit):
        hf.parse(["eval", "--model", "base", "--adapter-dir", "/tmp"])
    with pytest.raises(SystemExit):
        hf.parse(["train", "--grpo-rows", "x", "--max-usd", "-1"])
    with pytest.raises(SystemExit):
        hf.parse(["resample", "--trajectories", "x", "--rows", "y", "--k", "1"])


def test_job_ref_from_detached_json_output():
    out = 'some notice\n{"id": "6930aa0b1c2d3e4f5a6b7c8d", "name": "x", "url": "https://huggingface.co/jobs/a/b"}\n'
    assert hf._job_ref(out) == f"{hf.NAMESPACE}/6930aa0b1c2d3e4f5a6b7c8d"


def test_vllm_command_keeps_the_key_off_argv():
    cmd, served = remote.vllm_command(Path("/t.jinja"), Path("/a"))
    assert served == remote.LORA_NAME and "--api-key" not in cmd
    assert cmd[cmd.index("--lora-modules") + 1] == f"{remote.LORA_NAME}=/a"
    assert remote.vllm_command(Path("/t.jinja"), None)[1] == remote.BASE_MODEL


@pytest.mark.skipif(not MODAL_PYTHON.exists(), reason="modal client not available")
def test_remote_helpers_match_modal_branch_sample():
    choice = {
        "message": {
            "content": "c",
            "reasoning": "r",
            "tool_calls": [{"id": "1", "function": {"name": "submit", "arguments": None}}],
        }
    }
    request = {"id": "p", "messages": [{"role": "user", "content": "q"}], "tools": [], "sampling": {"max_tokens": 9}}
    probe = f"""
import json, sys
sys.path.insert(0, {str(REPO / "wallfacer" / "launch")!r})
import modal_branch_sample as m
cmd, served = m.serve_command("KEY", True)
print(json.dumps({{"cmd": cmd, "served": served, "msg": m.assistant_message({choice!r}),
                  "payload": m.request_payload({request!r}, "wallfacer", 6),
                  "forced": m.request_payload({request!r}, "wallfacer", 2, True)}}))
"""
    run = subprocess.run([str(MODAL_PYTHON), "-c", probe], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]
    modal = json.loads(run.stdout.strip().splitlines()[-1])
    assert remote.assistant_message(choice) == modal["msg"]
    assert remote.request_payload(request, "wallfacer", 6) == modal["payload"]
    assert remote.request_payload(request, "wallfacer", 2, True) == modal["forced"]
    assert modal["forced"]["tool_choice"] == {"type": "function", "function": {"name": "submit"}}
    cmd, served = remote.vllm_command(Path("/wf/qwen3.6-reasoning-effort.jinja"), Path("/adapter"))
    i = modal["cmd"].index("--api-key")
    assert cmd == modal["cmd"][:i] + modal["cmd"][i + 2 :] and served == modal["served"]


class _FakeApi:
    """Records what go() asks of the Hub; nothing leaves the machine."""

    calls: list = []

    def __init__(self, token=None):
        self.token = token

    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=None):
        self.calls.append(("create_repo", repo_id, repo_type, private))

    def repo_info(self, repo_id, repo_type=None):
        return type("Info", (), {"private": True})()

    def create_commit(self, repo_id, operations, repo_type=None, commit_message=None):
        self.calls.append(("commit", repo_id, [op.path_in_repo for op in operations]))
        return type("Commit", (), {"oid": "f" * 40})()

    def cancel_job(self, job_id, namespace=None):
        self.calls.append(("cancel", f"{namespace}/{job_id}"))


def _eval_plan():
    common = {"WF_REPO": hf.RUNS_REPO, "WF_PREFIX": "runs/e", "WF_INPUTS_REV": hf.INPUTS_REV_PLACEHOLDER}
    server = hf.JobSpec("serve", hf.VLLM_IMAGE, "h200", 600, common, ("HF_TOKEN", "VLLM_API_KEY"), {"routec": "e"})
    client_env = common | {"WF_SERVER_JOB": hf.SERVER_JOB_PLACEHOLDER}
    client = hf.JobSpec(
        "eval-client", hf.HALO_IMAGE, "cpu-xl", 600, client_env, ("HF_TOKEN", "VLLM_API_KEY"), {"routec": "e"}
    )
    return hf.Plan("eval", "e", "r", {"job.json": b"{}"}, [server, client], 100.0, [], {})


def _go(monkeypatch, tmp_path, fail_role=None):
    fake = type(sys)("huggingface_hub")
    fake.HfApi = _FakeApi
    fake.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: type("Op", (), {"path_in_repo": path_in_repo})()
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    _FakeApi.calls = []
    (tmp_path / "token").write_text("hf_secretvalue\n")
    monkeypatch.setattr(hf, "TOKEN_FILE", tmp_path / "token")
    monkeypatch.setattr(hf, "JOBS_ROOT", tmp_path / "jobs")
    submitted = []

    def fake_run(spec, mode, secret_env):
        assert mode == ["--detach", "--format", "json"] and secret_env["HF_TOKEN"] == "hf_secretvalue"
        assert not any("hf_secretvalue" in a or secret_env["VLLM_API_KEY"] in a for a in spec.argv())
        if spec.role == fail_role:
            raise SystemExit("submit failed")
        submitted.append(spec)
        return json.dumps({"id": f"id-{spec.role}"})

    monkeypatch.setattr(hf, "_hf_jobs_run", fake_run)
    hf.go(_eval_plan(), detach=True)
    return submitted


def test_go_uploads_then_submits_server_first_and_wires_the_client(monkeypatch, tmp_path):
    submitted = _go(monkeypatch, tmp_path)
    assert ("create_repo", hf.RUNS_REPO, "dataset", True) in _FakeApi.calls
    assert ("commit", hf.RUNS_REPO, ["runs/e/inputs/job.json"]) in _FakeApi.calls
    assert [s.role for s in submitted] == ["serve", "eval-client"]
    assert all(s.env["WF_INPUTS_REV"] == "f" * 40 for s in submitted)
    assert submitted[1].env["WF_SERVER_JOB"] == f"{hf.NAMESPACE}/id-serve"
    manifest = json.loads((tmp_path / "jobs" / "e.json").read_text())
    assert manifest["jobs"] == {"serve": f"{hf.NAMESPACE}/id-serve", "eval-client": f"{hf.NAMESPACE}/id-eval-client"}
    assert "hf_secretvalue" not in json.dumps(manifest)


def test_go_cancels_the_server_when_the_client_does_not_start(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="submit failed"):
        _go(monkeypatch, tmp_path, fail_role="eval-client")
    assert ("cancel", f"{hf.NAMESPACE}/id-serve") in _FakeApi.calls


def _eval_args(*argv: str):
    return hf.parse(["eval", *argv])


def test_eval_scores_the_whole_panel_unless_a_slice_is_named():
    args = _eval_args("--model", "base", "--split", "test")
    assert args.limit is None and args.offset == 0
    assert hf.eval_rows(args.offset, args.limit, 200) == range(0, 200)  # no silent 100-row default
    assert hf.eval_rows(200, 200, 600) == range(200, 400)
    with pytest.raises(SystemExit, match="not inside"):
        hf.eval_rows(500, 200, 600)  # past the end: refused, never cut short
    with pytest.raises(SystemExit, match="not inside"):
        hf.eval_rows(600, None, 600)
    with pytest.raises(SystemExit):
        _eval_args("--limit", "0")
    with pytest.raises(SystemExit):
        _eval_args("--offset", "-1")


def test_planner_tokens_per_model_and_base_needs_its_own_cap():
    base, lora = hf.eval_expected_s("base", 200), hf.eval_expected_s("lora", 200)
    assert hf.EVAL_GEN_TOKENS_PER_EPISODE["base"] >= 2 * hf.EVAL_GEN_TOKENS_PER_EPISODE["lora"]
    # base Panel T seed 0 measured 2,668 s + 260 s load; the plan must not be shorter
    assert base - hf.PULL_ALLOWANCE_S[hf.VLLM_IMAGE] >= 2668 + 260
    five = hf.timeout_for(5.0, ["h200", "cpu-xl"]) - hf.UPLOAD_GRACE_S
    assert lora < five < base  # a lora seed fits the default $5; a base seed does not
    assert base < hf.timeout_for(8.0, ["h200", "cpu-xl"]) - hf.UPLOAD_GRACE_S


def test_base_runs_one_seed_of_at_most_200_rows_per_job():
    with pytest.raises(SystemExit, match="one job per seed"):
        hf.eval_runs(_eval_args("--model", "base", "--split", "test", "--seeds", "3"), "test.jsonl", range(200))
    with pytest.raises(SystemExit, match="per 200 rows"):
        hf.eval_runs(_eval_args("--model", "base", "--split", "t2"), "t2.jsonl", range(600))
    runs, name = hf.eval_runs(
        _eval_args("--model", "base", "--split", "test", "--first-seed", "2"), "test.jsonl", range(200)
    )
    assert [r["seed"] for r in runs] == [2] and name is None and runs[0]["flags"] == []
    assert runs[0]["file"] == "/wfdata/test.jsonl" and runs[0]["rows"] == 200


def test_t2_slices_ship_their_lines_seeded(monkeypatch, tmp_path):
    lines = [json.dumps({"row": i}).encode() + b"\n" for i in range(600)]
    monkeypatch.setattr(hf, "check_episode_file", lambda panel: (tmp_path / "t2.jsonl", "d" * 64, lines))
    monkeypatch.setattr(
        hf.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=b"tar", stderr=b"")
    )
    args = _eval_args("--model", "base", "--split", "t2", "--offset", "200", "--limit", "200", "--max-usd", "8")
    plan = hf.plan_eval(args, "base-t2-r200-x", "x")
    job = json.loads(plan.inputs["job.json"])
    assert job["split"] == "test"  # T2's rows are generate split "test"
    (run,) = job["runs"]
    assert run["file"] == "/wfdata/t2.rows200-399.jsonl" and run["rows"] == 200
    assert run["flags"] == ["--allow_unfrozen"]  # a checked slice, still seeded (no --unseeded)
    assert plan.inputs["data/t2.rows200-399.jsonl"] == b"".join(lines[200:400])
    assert "data/t2.jsonl" not in plan.inputs
    assert any(line.startswith("PARTIAL PANEL: 200 of 600") for line in plan.lines)
    assert plan.local["rows"] == [200, 400] and plan.local["seeds"] == [0]
    assert plan.expected_s < plan.timeout_s - hf.UPLOAD_GRACE_S  # $8 covers one base slice
