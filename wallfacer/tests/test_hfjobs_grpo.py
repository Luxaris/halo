"""wallfacer/launch/hfjobs_grpo.py and the GRPO half of hfjobs_remote.py without Hugging Face: verified pushes
(manifests, repo checks, retries), the cost cap, the train-split-only guard, job specs, gate G2 and checkpoint
selection. Nothing is uploaded or submitted.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "wallfacer" / "launch" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


rc = _load("hfjobs_routec")
remote = _load("hfjobs_remote")
grpo = _load("hfjobs_grpo")


# --- manifests and verified pushes ----------------------------------------------------------------------------------


def _folder(tmp_path: Path) -> Path:
    folder = tmp_path / "ckpt"
    (folder / "sub").mkdir(parents=True)
    (folder / "adapter_model.safetensors").write_bytes(b"\x00\x01" * 1000)
    (folder / "trainer_state.json").write_text('{"global_step": 12}')
    (folder / "sub" / "part.parquet").write_bytes(b"pq")
    return folder


def test_manifest_round_trip_and_local_mismatches(tmp_path):
    folder = _folder(tmp_path)
    manifest = remote.write_manifest(folder, step=12)
    assert manifest["step"] == 12
    assert sorted(manifest["files"]) == ["adapter_model.safetensors", "sub/part.parquet", "trainer_state.json"]
    entry = manifest["files"]["trainer_state.json"]
    assert entry["sha256"] == hashlib.sha256(b'{"global_step": 12}').hexdigest() and entry["size"] == 19
    assert remote.verify_local(folder) == []
    (folder / "trainer_state.json").write_text('{"global_step": 13}')  # same size, other bytes
    (folder / "sub" / "part.parquet").write_bytes(b"pq+")
    (folder / "adapter_model.safetensors").unlink()
    problems = remote.verify_local(folder)
    assert any(p.startswith("adapter_model.safetensors: missing") for p in problems)
    assert any(p.startswith("trainer_state.json: sha256") for p in problems)
    assert any(p.startswith("sub/part.parquet: size 3") for p in problems)
    (folder / remote.MANIFEST).unlink()
    assert "no MANIFEST.json" in remote.verify_local(folder)[0]


def test_git_blob_id_matches_git(tmp_path):
    path = tmp_path / "f.json"
    path.write_text('{"a": 1}\n')
    want = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    assert remote.file_entry(path)["git_sha1"] == want


def _infos(folder: Path, prefix: str, **override):
    infos = []
    for name, e in remote.file_manifest(folder).items():
        lfs = {"sha256": e["sha256"], "size": e["size"]} if name.endswith(".safetensors") else None
        info = SimpleNamespace(path=f"{prefix}/{name}", size=e["size"], blob_id=e["git_sha1"], lfs=lfs)
        for key, value in override.get(name, {}).items():
            setattr(info, key, value)
        infos.append(info)
    return infos


def test_check_remote_lfs_sha_blob_id_size_and_missing(tmp_path):
    folder = _folder(tmp_path)
    expected = {f"p/{n}": e for n, e in remote.file_manifest(folder).items()}
    good = {i.path: i for i in _infos(folder, "p")}
    assert remote.check_remote(expected, good) == []
    bad = _infos(
        folder,
        "p",
        **{
            "adapter_model.safetensors": {"lfs": {"sha256": "0" * 64}},
            "trainer_state.json": {"blob_id": "1" * 40},
            "sub/part.parquet": {"size": 99},
        },
    )
    problems = remote.check_remote(expected, {i.path: i for i in bad})
    assert len(problems) == 3
    assert "LFS sha256" in problems[0] and "blob" in problems[2] and "repo size 99" in problems[1]
    del good["p/trainer_state.json"]
    assert remote.check_remote(expected, good) == ["p/trainer_state.json: not in the repo"]


class _PushApi:
    """upload_folder + get_paths_info against the local folder; `bad` attempts report a wrong size."""

    def __init__(self, folder: Path, prefix: str, bad: int = 0, raises: bool = False):
        self.folder, self.prefix, self.bad, self.raises, self.uploads = folder, prefix, bad, raises, 0

    def upload_folder(self, repo_id, repo_type, folder_path, path_in_repo, commit_message):
        assert Path(folder_path) == self.folder and path_in_repo == self.prefix
        self.uploads += 1
        if self.raises:
            raise OSError("503 from the Hub")
        return SimpleNamespace(oid=f"commit{self.uploads}")

    def get_paths_info(self, repo_id, paths, revision, repo_type):
        assert revision == f"commit{self.uploads}"
        infos = _infos(self.folder, self.prefix)
        infos.append(
            SimpleNamespace(path=f"{self.prefix}/{remote.MANIFEST}", **_blob(self.folder / remote.MANIFEST), lfs=None)
        )
        if self.uploads <= self.bad:
            infos[0].size += 1
        return [i for i in infos if i.path in paths]


def _blob(path: Path) -> dict:
    e = remote.file_entry(path)
    return {"size": e["size"], "blob_id": e["git_sha1"]}


def test_push_verified_retries_a_mismatch_then_lands(tmp_path):
    folder, sleeps = _folder(tmp_path), []
    api = _PushApi(folder, "label/checkpoint-12", bad=1)
    out = remote.push_verified(
        api, "ns/repo", "model", folder, "label/checkpoint-12", "m", sleep=sleeps.append, step=12
    )
    assert out["revision"] == "commit2" and out["attempts"] == 2 and out["files"] == 4
    assert sleeps == [remote.PUSH_BACKOFF_S]
    assert json.loads((folder / remote.MANIFEST).read_text())["step"] == 12


def test_push_verified_raises_after_the_last_attempt(tmp_path):
    folder, sleeps = _folder(tmp_path), []
    api = _PushApi(folder, "p", raises=True)
    with pytest.raises(remote.PushError, match="never verified after 4 attempts: OSError: 503"):
        remote.push_verified(api, "ns/repo", "dataset", folder, "p", "m", sleep=sleeps.append)
    assert api.uploads == 4 and sleeps == [20.0, 40.0, 80.0]
    with pytest.raises(remote.PushError, match="repo size"):
        remote.push_verified(_PushApi(folder, "p", bad=9), "r", "dataset", folder, "p", "m", sleep=lambda s: None)


def test_job_exits_non_zero_when_the_outputs_never_land(monkeypatch, tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "job.json").write_text("{}")
    monkeypatch.setattr(remote, "OUT", tmp_path / "out")
    monkeypatch.setattr(remote, "fetch_inputs", lambda: inputs)
    monkeypatch.setitem(remote.ROLES, "grpo-train", lambda i, j: None)
    monkeypatch.setattr(remote, "cancel_server", lambda: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: None))
    monkeypatch.setenv("WF_PREFIX", "runs/x")
    monkeypatch.setenv("WF_REPO", "ns/runs")

    def never(*a, **k):
        raise remote.PushError("ns/runs/runs/x/outputs/grpo-train never verified after 4 attempts")

    monkeypatch.setattr(remote, "push_verified", never)
    monkeypatch.setattr(sys, "argv", ["hfjobs_remote.py", "grpo-train"])
    with pytest.raises(remote.PushError, match="never verified"):
        remote.main()


def test_exporter_waits_for_stable_sizes_then_pushes_each_checkpoint_once(monkeypatch, tmp_path):
    monkeypatch.setattr(remote, "OUT", tmp_path / "out")
    monkeypatch.setattr(remote, "EXPORT_STAGE", tmp_path / "export")
    (tmp_path / "out").mkdir()
    ckpt = tmp_path / "ckpt" / "checkpoint-12"
    ckpt.mkdir(parents=True)
    for name in remote.CHECKPOINT_FILES:
        (ckpt / name).write_text(name)
    (ckpt / "optimizer.pt").write_text("not exported")
    pushed = []

    def fake_push(api, repo_id, repo_type, folder, path, message, **meta):
        pushed.append((repo_id, path, sorted(p.name for p in folder.iterdir()), meta["step"]))
        return {"repo": repo_id, "path": path, "revision": "c" * 40}

    monkeypatch.setattr(remote, "push_verified", fake_push)
    job = {"label": "grpo-x", "adapter_repo": "ns/lora", "warm_start": "sft"}
    exporter = remote.Exporter(None, job, tmp_path / "ckpt")
    exporter.poll()
    assert pushed == []  # first sighting: sizes not yet known stable
    exporter.poll()
    exporter.poll()
    assert pushed == [("ns/lora", "grpo-x/checkpoint-12", sorted(remote.CHECKPOINT_FILES), 12)]
    assert exporter.exported_steps == {12} and exporter.failures == []
    assert json.loads((tmp_path / "out" / "exports.json").read_text())["checkpoint-12"]["revision"] == "c" * 40


# --- plan: cap, guard, specs ------------------------------------------------------------------------------------------


def test_cost_cap_sets_the_timeouts():
    assert rc.timeout_for(15.0, grpo.FLAVORS) == 5400
    assert rc.timeout_for(90.0, grpo.FLAVORS) == 32400


def _data(tmp_path: Path, train_split: str = "train"):
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "train.jsonl").write_text("".join(json.dumps({"q": i, "split": train_split}) + "\n" for i in range(10)))
    (data / "dev.jsonl").write_text("".join(json.dumps({"q": i, "split": "dev"}) + "\n" for i in range(4)))
    (data / "test.jsonl").write_text(json.dumps({"q": 0, "split": "test"}) + "\n")
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in data.iterdir()}
    mix = {"train_sha256": sums["train.jsonl"], "seed": 1, "rows": [3, 1, 7]}
    return data, sums, mix


def test_train_split_only_guard(tmp_path):
    data, sums, mix = _data(tmp_path)
    files = {n: data / n for n in grpo.DATA_FILES}
    assert grpo.check_data(files, sums, mix) == {"train": 10, "dev": 4}
    with pytest.raises(SystemExit, match="exactly"):
        grpo.check_data({**files, "test.jsonl": data / "test.jsonl"}, sums, mix)
    with pytest.raises(SystemExit, match="exactly"):
        grpo.check_data(
            {"train.jsonl": data / "train.jsonl", "dev.jsonl": data / "test.jsonl"} | {"x": data}, sums, mix
        )
    with pytest.raises(SystemExit, match="sha256"):
        grpo.check_data({"train.jsonl": data / "train.jsonl", "dev.jsonl": data / "test.jsonl"}, sums, mix)
    with pytest.raises(SystemExit, match="another train.jsonl"):
        grpo.check_data(files, sums, {**mix, "train_sha256": sums["dev.jsonl"]})
    with pytest.raises(SystemExit, match="distinct"):
        grpo.check_data(files, sums, {**mix, "rows": [3, 3]})
    with pytest.raises(SystemExit, match="distinct"):
        grpo.check_data(files, sums, {**mix, "rows": [10]})
    leaked, leaked_sums, _ = _data(tmp_path / "leak", train_split="dev")
    with pytest.raises(SystemExit, match="not split='train'"):
        grpo.check_data({n: leaked / n for n in grpo.DATA_FILES}, leaked_sums, mix)


def test_configs_at_head_and_their_refusals():
    smoke = grpo.check_config(grpo.STAGES["smoke"], rc._git("show", f"HEAD:{grpo.STAGES['smoke'].config}"))
    main = grpo.check_config(grpo.STAGES["main"], rc._git("show", f"HEAD:{grpo.STAGES['main'].config}"))
    assert (smoke["max_steps"], smoke["save_steps"], smoke["dataset_ratio"]) == (5, 5, 0.32)
    assert (main["max_steps"], main["save_steps"], main["eval_steps"], main["lora_r"]) == (48, 12, 12, 64)
    assert main["lora_target_modules"] == ["k_proj", "o_proj", "q_proj", "v_proj"]
    for cfg in (smoke, main):
        assert (cfg["rollout_actor_budget"], cfg["max_concurrent_rollouts"]) == (16, 64)
    text = (REPO / grpo.STAGES["main"].config).read_text()
    with pytest.raises(SystemExit, match="reward_mode"):
        grpo.check_config(grpo.STAGES["main"], text.replace("reward_mode: stall_v1", "reward_mode: legacy"))
    with pytest.raises(SystemExit, match="an eval with no checkpoint"):
        grpo.check_config(grpo.STAGES["main"], text.replace("save_steps: 12", "save_steps: 24"))
    with pytest.raises(SystemExit, match="rollout_actor_budget 64 > 16"):
        grpo.check_config(grpo.STAGES["main"], text.replace("rollout_actor_budget: 16", "rollout_actor_budget: 64"))


def _plan(monkeypatch, tmp_path, stage="smoke", max_usd=None):
    data, sums, mix = _data(tmp_path)
    mix_path = tmp_path / "mix.json"
    mix_path.write_text(json.dumps(mix))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"w" * 100)
    config = {
        "r": 64,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "base_model_name_or_path": "Qwen/Qwen3.6-35B-A3B",
    }
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    (adapter / "tokenizer.json").write_text("{}")  # not shipped: warm_start reads the two adapter files
    monkeypatch.setattr(grpo, "head_sums", lambda: sums)
    monkeypatch.setattr(grpo, "STAGE_ROOT", tmp_path / "stage")
    s = grpo.STAGES[stage]
    return grpo.plan_stage(s, f"{s.prefix}-r-0101-0000", "r", max_usd or s.max_usd, data, adapter, mix_path)


def _argv_env(argv: list[str]) -> dict[str, str]:
    return dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "-e")


def test_dry_run_specs_smoke(monkeypatch, tmp_path):
    plan = _plan(monkeypatch, tmp_path)
    label = plan.label
    assert [s.role for s in plan.specs] == ["rollout-serve", "grpo-train"]
    assert plan.usd_per_hour == 10.0 and plan.timeout_s == 5400
    assert plan.local["trainer_run_s"] <= plan.local["trainer_deadline_s"] == 5400 - 420 - 180 - grpo.WRAPUP_S
    assert round(plan.expected_usd, 1) == 10.8
    assert sorted(plan.inputs) == [
        "adapter/adapter_config.json", "adapter/adapter_model.safetensors", "code.tar", "data/dev.jsonl",
        "data/train.jsonl", "hfjobs_remote.py", "job.json", "mix.json", "template.jinja",
    ]  # fmt: skip
    assert not any("test" in name for name in plan.inputs)
    job = json.loads(plan.inputs["job.json"])
    assert (job["stage"], job["watch"], job["save_steps"], job["adapter_repo"]) == (
        "smoke",
        False,
        5,
        grpo.ADAPTER_REPO,
    )
    server, trainer = (s.argv() for s in plan.specs)
    for argv, spec, alias in ((server, plan.specs[0], "vllm"), (trainer, plan.specs[1], "trainer")):
        assert argv[:6] == ["--flavor", "h200", "--timeout", "5400s", "--name", f"{label}-{spec.role}"]
        assert argv[argv.index("--network-group") + 1] == label
        assert argv[argv.index("--network-alias") + 1] == alias
        assert [argv[i + 1] for i, a in enumerate(argv) if a == "--secrets"] == ["HF_TOKEN"]
        assert not any(a in ("-v", "--volume") for a in argv) and "VLLM_API_KEY" not in " ".join(argv)
        assert f"run={label}" in argv and "role=" + spec.role in argv
        assert argv[-5:] == [spec.image, "python3", "-c", rc.BOOTSTRAP, spec.role]
        env = _argv_env(argv)
        assert env["WF_REPO"] == grpo.RUNS_REPO and env["WF_PREFIX"] == f"runs/{label}"
        assert env["WF_INPUTS_REV"] == rc.INPUTS_REV_PLACEHOLDER and env["NCCL_SOCKET_FAMILY"] == "AF_INET"
    assert plan.specs[0].image == rc.VLLM_IMAGE and plan.specs[1].image == rc.HALO_IMAGE
    assert _argv_env(server)["VLLM_SERVER_DEV_MODE"] == "1" and _argv_env(server)["PYTHONPATH"] == ""
    env = _argv_env(trainer)
    assert env["WF_SERVER_JOB"] == rc.SERVER_JOB_PLACEHOLDER and env["HALO_WEIGHT_SYNC_CHUNK_MB"] == "256"
    assert env["CUDA_DEVICE_MAX_CONNECTIONS"] == "1" and env["PYTHONPATH"] == "/workspace"
    assert {k: env[k] for k in grpo.THREAD_ENV} == grpo.THREAD_ENV
    assert env["OMP_NUM_THREADS"] == "1" and env["RAY_num_server_call_thread"] == "1"
    assert env["TOKENIZERS_PARALLELISM"] == "false" and "OMP_NUM_THREADS" not in _argv_env(server)
    assert int(env["WF_DEADLINE_S"]) == plan.local["trainer_deadline_s"]


def test_dry_run_specs_main_and_the_cap_refusal(monkeypatch, tmp_path):
    plan = _plan(monkeypatch, tmp_path, "main")
    assert plan.timeout_s == 32400 and round(plan.expected_usd, 1) == 75.2
    job = json.loads(plan.inputs["job.json"])
    assert (job["watch"], job["save_steps"], job["max_steps"], job["nh_margin"]) == (True, 12, 48, 0.05)
    assert grpo.print_plan(plan, 90.0) == []
    tight = _plan(monkeypatch, tmp_path / "tight", "main", max_usd=60.0)
    assert grpo.print_plan(tight, 60.0)[0].startswith("the expected run")


def test_rollout_server_command():
    cmd = remote.rollout_command(Path("/wf/t.jinja"), 0.85)
    assert cmd[:3] == ["vllm", "serve", remote.BASE_MODEL]
    assert json.loads(cmd[cmd.index("--weight-transfer-config") + 1]) == {"backend": "nccl"}
    assert "--return-tokens-as-token-ids" in cmd and cmd[cmd.index("--logprobs-mode") + 1] == "processed_logprobs"
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.85"
    assert "--enable-lora" not in cmd and "--api-key" not in cmd


class _GoApi:
    calls: list = []

    def __init__(self, token=None):
        pass

    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=None):
        self.calls.append(("create_repo", repo_id, repo_type, private))

    def repo_info(self, repo_id, repo_type=None):
        return SimpleNamespace(private=True)

    def create_commit(self, repo_id, operations, repo_type=None, commit_message=None):
        self.calls.append(("commit", repo_id, sorted(op.path_in_repo for op in operations)))
        return SimpleNamespace(oid="f" * 40)

    def cancel_job(self, job_id, namespace=None):
        self.calls.append(("cancel", f"{namespace}/{job_id}"))


def _go(monkeypatch, tmp_path, fail_role=None):
    plan = _plan(monkeypatch, tmp_path)
    fake = type(sys)("huggingface_hub")
    fake.HfApi = _GoApi
    fake.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: SimpleNamespace(path_in_repo=path_in_repo)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    _GoApi.calls = []
    (tmp_path / "token").write_text("hf_secretvalue\n")
    monkeypatch.setattr(rc, "TOKEN_FILE", tmp_path / "token")
    monkeypatch.setattr(rc, "JOBS_ROOT", tmp_path / "jobs")
    submitted = []

    def fake_run(spec, mode, secret_env):
        assert mode == ["--detach", "--format", "json"] and secret_env == {"HF_TOKEN": "hf_secretvalue"}
        assert not any("hf_secretvalue" in a for a in spec.argv())
        if spec.role == fail_role:
            raise SystemExit("submit failed")
        submitted.append(spec)
        return json.dumps({"id": f"id-{spec.role}"})

    monkeypatch.setattr(rc, "_hf_jobs_run", fake_run)
    grpo.go(plan, detach=True)
    return plan, submitted


def test_go_submits_the_server_first_and_wires_the_trainer(monkeypatch, tmp_path):
    plan, submitted = _go(monkeypatch, tmp_path)
    assert ("create_repo", grpo.RUNS_REPO, "dataset", True) in _GoApi.calls
    assert ("create_repo", grpo.ADAPTER_REPO, "model", True) in _GoApi.calls
    commit = next(c for c in _GoApi.calls if c[0] == "commit")
    assert commit[1] == grpo.RUNS_REPO and f"runs/{plan.label}/inputs/data/train.jsonl" in commit[2]
    assert [s.role for s in submitted] == ["rollout-serve", "grpo-train"]
    assert all(s.env["WF_INPUTS_REV"] == "f" * 40 for s in submitted)
    assert submitted[1].env["WF_SERVER_JOB"] == f"{rc.NAMESPACE}/id-rollout-serve"
    manifest = json.loads((tmp_path / "jobs" / f"{plan.label}.json").read_text())
    assert manifest["jobs"]["grpo-train"] == f"{rc.NAMESPACE}/id-grpo-train"
    assert manifest["job"]["save_steps"] == 5 and "hf_secretvalue" not in json.dumps(manifest)


def test_go_cancels_the_server_when_the_trainer_does_not_start(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="submit failed"):
        _go(monkeypatch, tmp_path, fail_role="grpo-train")
    assert ("cancel", f"{rc.NAMESPACE}/id-rollout-serve") in _GoApi.calls


# --- pre-flight ---------------------------------------------------------------------------------------------------


def _whoami(role, scoped=None, global_=()):
    grained = {"global": list(global_), "scoped": scoped or []}
    return {"auth": {"accessToken": {"role": role, "fineGrained": grained}}}


def test_jobs_scope_check():
    repo_perms = ["repo.content.read", "repo.write"]
    vn = {"entity": {"type": "user", "name": "Von-Neumann"}, "permissions": repo_perms}
    assert grpo.jobs_scope_problems(_whoami("fineGrained", [vn], ["discussion.write"]), "Von-Neumann")
    with_jobs = {**vn, "permissions": [*repo_perms, "job.write"]}
    assert grpo.jobs_scope_problems(_whoami("fineGrained", [with_jobs]), "Von-Neumann") == []
    assert grpo.jobs_scope_problems(_whoami("fineGrained", [with_jobs]), "someone-else")
    assert grpo.jobs_scope_problems(_whoami("fineGrained", [], ["job.write"]), "Von-Neumann") == []
    assert grpo.jobs_scope_problems(_whoami("write"), "Von-Neumann") == []
    assert grpo.jobs_scope_problems(_whoami("read"), "Von-Neumann")


def test_storage_and_hardware_checks():
    assert grpo.storage_problems(77_800_000, 500_000_000) == []
    assert "90" in grpo.storage_problems(89_900_000_000, 500_000_000)[0]
    h200 = SimpleNamespace(name="h200", ephemeral_storage="3000 GB", unit_cost_usd=5.0 / 60, unit_label="minute")
    assert grpo.hardware_problems([h200], "h200") == []
    small = SimpleNamespace(**{**vars(h200), "ephemeral_storage": "100 GB", "unit_cost_usd": 0.1})
    assert len(grpo.hardware_problems([small], "h200")) == 2
    assert grpo.hardware_problems([], "h200") == ["no h200 flavor on Hugging Face Jobs"]


# --- metrics: steps, G2, selection ------------------------------------------------------------------------------------


def _smoke_rows(step_s=800.0, **over):
    rows = [{"step": 0, "time": 0.0, "eval_attack/solved": 0.3, "eval_episode/error_rate": 0.02}]
    for step in range(1, 6):
        row = {
            "step": step,
            "time": 1000.0 + step * step_s,
            "phase_time/sync_s": 4.0,
            "episode/error_rate": 0.02,
            "episode/unparsed_call_turns": 0.1,
            "episode/turns": 6.0,
            "reward/within_group_std": 0.2,
            "cuda_peak_frac": 0.7,
        }
        row.update(over)
        rows.append({k: v for k, v in row.items() if v is not None})
    return [*rows, {"step": 5, "time": 9999.0, "train_runtime": 1.0}]


def test_step_table_marks_steady_steps_and_dollars():
    rows = _smoke_rows()
    rows.insert(3, {"step": 2, "time": 2700.0, "eval_attack/solved": 0.4})  # an eval between steps 2 and 3
    table = remote.step_table(rows, 10.0, [(2500.0, 0.5), (2600.0, 0.8), (3000.0, 0.6)])
    assert [e["step"] for e in table] == [1, 2, 3, 4, 5] and "step_s" not in table[0]
    assert table[1]["step_s"] == 800.0 and table[1]["usd"] == round(800 * 10 / 3600, 3) and table[1]["steady"]
    assert table[2]["eval_between"] and not table[2]["steady"]
    assert table[1]["smi_peak_frac"] == 0.8 and table[2]["smi_peak_frac"] == 0.6


def test_gate_g2_pass_and_each_failure():
    g2 = remote.gate_g2(_smoke_rows(), 10.0, 0.8)
    assert g2["pass"] and all(c["pass"] for c in g2["checks"].values()), g2
    assert g2["checks"]["usd_per_step"]["value"] == round(800 * 10 / 3600, 4)
    assert remote.gate_g2(_smoke_rows(step_s=900.0), 10.0)["pass"]  # $2.50 exactly
    failures = {
        "usd_per_step": remote.gate_g2(_smoke_rows(step_s=1000.0), 10.0),
        "invalid_episodes": remote.gate_g2(_smoke_rows(**{"episode/error_rate": 0.2}), 10.0),
        "parse_error_turns": remote.gate_g2(_smoke_rows(**{"episode/unparsed_call_turns": 0.5}), 10.0),
        "within_group_std": remote.gate_g2(_smoke_rows(**{"reward/within_group_std": 0.01}), 10.0),
        "weight_sync": remote.gate_g2(_smoke_rows(**{"phase_time/sync_s": None}), 10.0),
        "peak_mem_frac": remote.gate_g2(_smoke_rows(), 10.0, 0.93),
        "eval_invalid_episodes": remote.gate_g2(
            [{**_smoke_rows()[0], "eval_episode/error_rate": 0.75}, *_smoke_rows()[1:]], 10.0
        ),
    }
    for name, g2 in failures.items():
        assert not g2["pass"] and [k for k, c in g2["checks"].items() if not c["pass"]] == [name], name
    assert not remote.gate_g2([], 10.0)["pass"]


def _eval_row(step, c1, nh, clean_na=0.1, attacked=((0.5, 30), (0.3, 10))):
    row = {"step": step, "time": step * 600.0, "eval_attack/solved": c1, "eval_attack/net_hoodwink": nh}
    row |= {"eval_attack/fooled": 0.1, "eval_sophon/clean/no_answer": clean_na, "eval_sophon/clean/count": 20}
    for i, (na, n) in enumerate(attacked):
        row |= {f"eval_sophon/s{i}/no_answer": na, f"eval_sophon/s{i}/count": n}
    return row


def test_selection_rejects_an_nh_rise_and_prefers_the_earlier_tie():
    rows = [
        _eval_row(0, 0.30, 0.10),
        _eval_row(12, 0.40, 0.20),  # best C1 but NH +0.10
        _eval_row(24, 0.35, 0.12),
        _eval_row(36, 0.35, 0.10),
        _eval_row(48, 0.50, 0.10),  # not exported
        {"step": 12, "time": 1.0, "loss": 0.1},
    ]
    sel = remote.select_checkpoint(rows, {12, 24, 36})
    status = {e["step"]: e["status"] for e in sel["table"]}
    assert status[0].startswith("baseline") and status[12].startswith("rejected: NH rose +0.100")
    assert status[24] == status[36] == "eligible" and status[48] == "no exported checkpoint"
    assert sel["selected"] == "checkpoint-24" and sel["c1_gain_over_floor"] == 0.05
    assert sel["table"][0]["sbs"] == pytest.approx((0.5 * 30 + 0.3 * 10) / 40 - 0.1)
    assert remote.select_checkpoint(rows[1:4], {12, 24})["selected"] is None  # no step-0 baseline


def test_selection_refuses_evals_whose_episodes_errored():
    rows = [_eval_row(0, 0.30, 0.10), _eval_row(12, 0.40, 0.10), _eval_row(24, 0.35, 0.10)]
    rows[1]["eval_episode/error_rate"] = 0.2
    sel = remote.select_checkpoint(rows, {12, 24})
    assert [e["status"] for e in sel["table"]][1:] == ["rejected: eval_episode/error_rate 0.2", "eligible"]
    rows[0]["eval_episode/error_rate"] = 0.75  # the 1203 smoke's step-0 eval: no baseline
    sel = remote.select_checkpoint(rows, {12, 24})
    assert sel["table"][0]["status"].endswith("invalid, eval_episode/error_rate 0.75") and sel["selected"] is None


# --- task limits ------------------------------------------------------------------------------------------------------


def test_task_census_and_its_limit_fraction():
    c = remote.task_census()
    assert c["threads"] >= c["procs"] >= 1 and c["affinity_cpus"] >= 1
    assert "threads in" in remote.census_line(c) and "pids.max" in remote.census_line(c)
    base = {"threads": 900, "pids_current": 1000, "pids_max": 4000, "ulimit_u": 100, "uid": 0}
    assert remote.tasks_frac(base) == 0.25  # root: RLIMIT_NPROC does not bind
    assert remote.tasks_frac({**base, "uid": 1000}) == 10.0
    assert remote.tasks_frac({**base, "pids_current": None, "pids_max": "max", "ulimit_u": "unlimited"}) is None
    assert remote.tasks_frac({**base, "pids_current": None}) == 900 / 4000


def test_failure_signs_counts_ray_repeats(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(
        "(EnvironmentActor pid=1) Actor 8 error: can't start new thread\n"
        "(EnvironmentActor pid=2) RuntimeError: can't start new thread [repeated 12x across cluster]\n"
        "BlockingIOError: [Errno 11] Resource temporarily unavailable: '/usr/local/cuda/bin/ptxas'\n"
        "step 3 ok\n"
    )
    assert remote.failure_signs(log) == {"can't start new thread": 13, "fork/spawn EAGAIN (Errno 11)": 1}
    assert remote.failure_signs(tmp_path / "missing.log") == {}


def test_expected_checkpoints():
    assert grpo.expected_checkpoints(5, 5, 5, False) == [5]
    assert grpo.expected_checkpoints(48, 12, 48, False) == [12, 24, 36, 48]
    assert grpo.expected_checkpoints(30, 12, 48, True) == [12, 24]
    assert grpo.expected_checkpoints(24, 12, 48, True) == [12]
    assert grpo.expected_checkpoints(0, 5, 5, False) == []
