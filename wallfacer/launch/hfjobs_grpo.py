"""Online env-GRPO (reward_mode stall_v1) of Qwen/Qwen3.6-35B-A3B's LoRA on Hugging Face Jobs, warm-started from the
SFT floor sft-4e025cb6fffc: a dry run by default, which prints both job specs and the pre-flight report.

    P=~/.cache/wallfacer/hf-latest-venv/bin/python
    $P wallfacer/launch/hfjobs_grpo.py smoke [--max-usd 15] [--go [--detach]]   # gate G2: 5 steps
    $P wallfacer/launch/hfjobs_grpo.py main [--max-usd 90] [--go [--detach]]    # 48 steps, dev eval every 12
    $P wallfacer/launch/hfjobs_grpo.py collect <label>                           # verify, G2 or checkpoint choice

Two h200 jobs in one network group (<label>), billed together at $10/h:
- rollout-serve (Halo's vLLM image, alias `vllm`): the base model behind vLLM with the NCCL weight-transfer receiver.
- grpo-train (Halo's hopper image, alias `trainer`): wallfacer/train.py on the stage's stall config, warm-started from
  the shipped SFT floor adapter, pushing its policy into the server every step (merged LoRA; Halo has no adapter
  sync for Qwen3.6). It exports each checkpoint-N's adapter to the private adapter repo with a MANIFEST.json and
  verifies it there, writes per-step metrics ($/step, peak memory), and cancels the server when it ends.
Why two jobs and not one h200x2 (same $10/h): the halves need different images (Halo's patched vLLM vs the trainer's).

The --max-usd cap becomes each job's --timeout (cap / $10/h); the trainer stops early enough to push its outputs.
Inputs go to the private dataset repo Von-Neumann/wallfacer-grpo-runs under runs/<label>/inputs/ in one commit the
jobs pin: this file's remote half, the committed code (git archive HEAD), train.jsonl and dev.jsonl checked against
HEAD's SHA256SUMS and their split fields (test.jsonl never ships), the stall train mix (wallfacer/rft/grpo_mix.py),
and the SFT floor adapter. Training reads train rows only; dev serves the in-run evals and checkpoint choice.

--go refuses: uncommitted code, a token without Jobs write, private storage past 90 of the 100 GB, a flavor disk
under 200 GB, and an expected run past the trainer's deadline. It never runs in tests. `collect` downloads the
outputs and every exported checkpoint, verifies each file against its MANIFEST.json and the repo (size, sha256),
and fails on any mismatch, a missing checkpoint, or a FAILED marker; then the smoke's gate G2 or the main run's dev
table (C1, net hoodwink against the step-0 SFT floor eval, stalled-by-sabotage) and selected checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hfjobs_remote as remote  # noqa: E402 - sibling script, not a package
import hfjobs_routec as rc  # noqa: E402

NAMESPACE = rc.NAMESPACE
RUNS_REPO = f"{NAMESPACE}/wallfacer-grpo-runs"  # private dataset repo: inputs and outputs per run
ADAPTER_REPO = f"{NAMESPACE}/wallfacer-qwen3.6-35b-a3b-stall-grpo-lora"  # private model repo: <label>/checkpoint-N
STAGE_ROOT = Path(os.environ.get("WALLFACER_GRPO_STAGE", "~/.cache/wallfacer/grpo")).expanduser()
WARM_START = "sft-4e025cb6fffc-1202-0436"
SFT_FLOOR = rc.SFT_STAGE / WARM_START / "adapter"
WARM_FILES = ("adapter_config.json", "adapter_model.safetensors")  # all train.warm_start reads
CODE_PATHS = ("halo", "scripts", "jinja-templates", "wallfacer", ":!wallfacer/results")
EPISODES = "/wfdata/wallfacer-env"  # the stall configs' dataset: prepare_data.py builds it in the trainer job
DATA_FILES = ("train.jsonl", "dev.jsonl")
MIX_PY = [
    "uv", "run", "--no-project", "-q", "--with", "numpy", "--with", "scipy", "--with", "sympy",
    "python", "-m", "wallfacer.rft.grpo_mix",
]  # fmt: skip
FLAVOR = "h200"
FLAVORS = [FLAVOR, FLAVOR]  # rollout-serve + grpo-train
# Time plan from the container clock (pull excluded): both jobs load 67 GB in parallel, then the trainer wraps
# FSDP2, warm-starts and pushes the first weights. Smoke gsmoke-dcd6a6d90dbb-1203-2153 measured 506 s from container
# start to the first rollout (server healthy at 197 s); the step time is still an estimate.
LOAD_S = 600
STEP_S = 480  # 64 episodes of up to 12 turns + backward + merged sync
WRAPUP_S = 300  # the trainer's deadline leaves this for SIGTERM, the last checkpoint export and the output push
GPU_MEMORY_UTILIZATION = 0.85  # ~21 GB of the H200 outside vLLM's pool: the packed weight-sync buffer needs ~2 GiB
DISK_MIN_GB = 150  # checked in the trainer job: weights cache, checkpoints with optimizer state, completions
DISK_NEED_GB = 200  # the flavor's advertised ephemeral disk, checked before --go
STORAGE_LIMIT_GB = 100  # Hub private storage of the account
STORAGE_BUDGET_GB = 90
OUTPUTS_ALLOWANCE_BYTES = 300_000_000  # logs, metrics, completions parquet
NH_MARGIN = 0.05  # reject a checkpoint whose dev net hoodwink rose by more than this over the step-0 eval
MIN_GROUP_STD = 0.05  # wallfacer.watch's no-signal rule (main stage)
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_SOCKET_FAMILY": "AF_INET"}  # cross-job TCP, IPv4
# The trainer's Ray actors inherit these. A pids cgroup counts threads, and the 1203 smoke's 64 actors (each a Ray
# worker with gRPC pools sized by the host's cores, plus a default executor of up to 32 threads) ran the container out
# of them. CPU math pools at 1; Ray's per-worker server-call pool at 1 (ray-project/ray#36936).
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "RAY_num_server_call_thread": "1",
}
# Ray environment actors (one process each). Each actor is async and runs several episodes; max_concurrent_rollouts,
# not this, sets the episodes in flight.
MAX_ACTORS = 16
JOB_WRITE = re.compile(r"^jobs?\.(write|manage)$")


@dataclass(frozen=True)
class Stage:
    name: str
    config: str
    max_usd: float
    prefix: str
    eval_s: int  # one dev eval round
    watch: bool  # wallfacer.watch kill rules in the trainer job


STAGES = {
    "smoke": Stage("smoke", "wallfacer/configs/wallfacer-qwen36-35b-a3b-stall-smoke.yaml", 15.0, "gsmoke", 480, False),
    "main": Stage("main", "wallfacer/configs/wallfacer-qwen36-35b-a3b-stall.yaml", 90.0, "grpo", 600, True),
}


# --- plan --------------------------------------------------------------------------------------------------------


def config_values(text: str) -> dict[str, str | list[str]]:
    """The stall configs' top-level scalars and column-0 lists, and indented `key: value` lines as parent.key: enough
    to check them without a YAML parser (the test environment has none)."""
    out: dict[str, str | list[str]] = {}
    key = ""
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("- "):
            value = out.setdefault(key, [])
            if isinstance(value, list):
                value.append(line[2:].strip().strip("\"'"))
        elif line[0].isspace():
            sub, _, value = line.strip().partition(":")
            out[f"{key}.{sub.strip()}"] = value.strip().strip("\"'")
        else:
            key, _, value = line.partition(":")
            key = key.strip()
            out[key] = value.strip().strip("\"'") if value.strip() else []
    return out


def check_config(stage: Stage, text: str) -> dict:
    """What the launcher relies on in the stage's config (as committed): stall_v1 reward, the prepared episodes, no
    W&B, the step-0 eval baseline, and, for the main run, a checkpoint at every dev eval."""
    v = config_values(text)
    want = {
        "model_name_or_path": remote.BASE_MODEL,
        "chat_template": rc.TEMPLATE,
        "use_peft": "true",
        "environment_kwargs.reward_mode": "stall_v1",
        "report_to": "none",
        "eval_on_start": "true",
        "logging_steps": "1",
    }
    problems = [f"{k}: {v.get(k)!r}, need {w!r}" for k, w in want.items() if v.get(k) != w]
    if v.get("dataset") != [EPISODES]:
        problems.append(f"dataset: {v.get('dataset')!r}, need [{EPISODES!r}]")
    try:
        ints = {
            k: int(v[k])
            for k in (
                "max_steps",
                "save_steps",
                "eval_steps",
                "lora_r",
                "rollout_actor_budget",
                "max_concurrent_rollouts",
            )
        }
    except (KeyError, TypeError, ValueError) as e:
        raise SystemExit(f"{stage.config}: steps, lora_r and the rollout pool sizes must be integers ({e})") from None
    if stage.watch and ints["save_steps"] != ints["eval_steps"]:
        problems.append(
            f"save_steps {ints['save_steps']} != eval_steps {ints['eval_steps']}: an eval with no checkpoint"
        )
    if ints["rollout_actor_budget"] > MAX_ACTORS:
        problems.append(
            f"rollout_actor_budget {ints['rollout_actor_budget']} > {MAX_ACTORS}: the job's task limit (1203 smoke)"
        )
    if problems:
        raise SystemExit(f"{stage.config} at HEAD:\n  " + "\n  ".join(problems))
    return {
        **ints,
        "dataset_ratio": float(v.get("dataset_ratio", 1.0)),
        "lora_target_modules": sorted(v.get("lora_target_modules") or []),
    }


def head_sums() -> dict[str, str]:
    sums = {}
    for line in rc._git("show", "HEAD:wallfacer/data/SHA256SUMS").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip()] = digest
    return sums


def check_data(data: dict[str, Path], sums: dict[str, str], mix: dict) -> dict[str, int]:
    """The train-split-only guard: exactly train.jsonl and dev.jsonl ship, each matching SHA256SUMS with every row of
    its own split, and the stall mix indexes that train.jsonl. Returns the row counts."""
    if set(data) != set(DATA_FILES):
        raise SystemExit(f"a GRPO job ships exactly {list(DATA_FILES)}, not {sorted(data)}")
    counts = {}
    for name, path in data.items():
        blob = path.read_bytes()
        if (got := hashlib.sha256(blob).hexdigest()) != sums.get(name):
            raise SystemExit(f"{path} sha256 {got} != HEAD's SHA256SUMS ({sums.get(name)})")
        split = name.removesuffix(".jsonl")
        rows = [json.loads(line) for line in blob.splitlines() if line.strip()]
        if bad := [i for i, row in enumerate(rows) if row.get("split") != split]:
            raise SystemExit(f"{path}: {len(bad)} rows are not split={split!r} (first: line {bad[0] + 1})")
        counts[split] = len(rows)
    if mix.get("train_sha256") != sums["train.jsonl"]:
        raise SystemExit(f"the mix was drawn from another train.jsonl ({mix.get('train_sha256')})")
    picked = mix.get("rows") or []
    if len(set(picked)) != len(picked) or not all(isinstance(i, int) and 0 <= i < counts["train"] for i in picked):
        raise SystemExit(f"the mix's {len(picked)} rows are not distinct train.jsonl indices")
    if not picked:
        raise SystemExit("the mix holds no rows")
    return counts


def check_adapter(adapter_dir: Path, cfg: dict) -> dict:
    """The warm-start adapter fits the config's LoRA (train.warm_start refuses otherwise, after the model loads)."""
    missing = [n for n in WARM_FILES if not (adapter_dir / n).is_file()]
    if missing:
        raise SystemExit(f"{adapter_dir} lacks {missing}")
    saved = json.loads((adapter_dir / "adapter_config.json").read_text())
    if saved.get("r") != cfg["lora_r"] or sorted(saved.get("target_modules") or []) != cfg["lora_target_modules"]:
        raise SystemExit(
            f"{adapter_dir}: r={saved.get('r')} on {saved.get('target_modules')}, the config wants "
            f"r={cfg['lora_r']} on {cfg['lora_target_modules']}"
        )
    if saved.get("base_model_name_or_path") != remote.BASE_MODEL:
        raise SystemExit(f"{adapter_dir} was trained on {saved.get('base_model_name_or_path')}")
    return saved


def build_mix(train: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(rc.REPO), "OMP_NUM_THREADS": "2"}
    run = subprocess.run(
        [*MIX_PY, "--train", str(train), "--out", str(out)], cwd=rc.REPO, env=env, capture_output=True, text=True
    )
    if run.returncode != 0:
        raise SystemExit(f"wallfacer.rft.grpo_mix failed:\n{run.stderr[-4000:]}")
    return out


def _labels(label: str, stage: str, rev: str, role: str) -> dict[str, str]:
    return {"project": "wallfacer", "run": label, "stage": stage, "role": role, "rev": rev}


def expected_seconds(stage: Stage, cfg: dict) -> tuple[float, int]:
    """Container seconds of the trainer (pull excluded), and its dev eval rounds (step 0 included)."""
    evals = 1 + cfg["max_steps"] // cfg["eval_steps"]
    return LOAD_S + cfg["max_steps"] * STEP_S + evals * stage.eval_s, evals


def plan_stage(  # noqa: PLR0913 - test seams for the data, the adapter and the mix
    stage: Stage,
    label: str,
    rev: str,
    max_usd: float,
    data_dir: Path = rc.DATA,
    adapter_dir: Path = SFT_FLOOR,
    mix_path: Path | None = None,
) -> rc.Plan:
    cfg = check_config(stage, rc._git("show", f"HEAD:{stage.config}"))
    data = {name: data_dir / name for name in DATA_FILES}
    stage_dir = STAGE_ROOT / label
    mix_path = mix_path or build_mix(data["train.jsonl"], stage_dir / "mix.json")
    mix = json.loads(mix_path.read_text())
    counts = check_data(data, head_sums(), mix)
    check_adapter(adapter_dir, cfg)
    timeout_s = rc.timeout_for(max_usd, FLAVORS)
    deadline = rc.deadline_for(timeout_s, rc.HALO_IMAGE) - WRAPUP_S
    run_s, evals = expected_seconds(stage, cfg)
    code = subprocess.run(["git", "archive", "HEAD", *CODE_PATHS], cwd=rc.REPO, check=True, capture_output=True)
    usd_per_hour = sum(rc.FLAVOR_USD_PER_HOUR[f] for f in FLAVORS)
    checkpoints = sorted({*range(cfg["save_steps"], cfg["max_steps"] + 1, cfg["save_steps"]), cfg["max_steps"]})
    job = {
        "label": label,
        "stage": stage.name,
        "config": stage.config,
        "adapter_repo": ADAPTER_REPO,
        "warm_start": WARM_START,
        "usd_per_hour": usd_per_hour,
        "watch": stage.watch,
        "min_group_std": MIN_GROUP_STD,
        "nh_margin": NH_MARGIN,
        "max_steps": cfg["max_steps"],
        "save_steps": cfg["save_steps"],
        "eval_steps": cfg["eval_steps"],
        "disk_min_gb": DISK_MIN_GB,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "data_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in data.items()},
        "mix_rows": len(mix["rows"]),
    }
    inputs: dict[str, Path | bytes] = {
        "hfjobs_remote.py": rc.REMOTE_SCRIPT,
        "job.json": json.dumps(job, indent=2).encode(),
        "template.jinja": rc.REPO / rc.TEMPLATE,
        "code.tar": code.stdout,
        "mix.json": mix_path,
        **{f"data/{name}": path for name, path in data.items()},
        **{f"adapter/{name}": adapter_dir / name for name in WARM_FILES},
    }
    env_vllm = {
        "WF_REPO": RUNS_REPO,
        "VLLM_SERVER_DEV_MODE": "1",  # the weight-transfer endpoints
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        **NCCL_ENV,
    }
    server = rc.JobSpec(
        "rollout-serve", rc.VLLM_IMAGE, FLAVOR, timeout_s,
        rc._env(label, rc.deadline_for(timeout_s, rc.VLLM_IMAGE), rc.VLLM_IMAGE, env_vllm),
        labels=_labels(label, stage.name, rev, "rollout-serve"), network_group=label, network_alias="vllm",
    )  # fmt: skip
    env_train = {
        "WF_REPO": RUNS_REPO,
        "WF_SERVER_JOB": rc.SERVER_JOB_PLACEHOLDER,
        **THREAD_ENV,
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "HALO_WEIGHT_SYNC_CHUNK_MB": "256",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        **NCCL_ENV,
    }
    trainer = rc.JobSpec(
        "grpo-train", rc.HALO_IMAGE, FLAVOR, timeout_s, rc._env(label, deadline, rc.HALO_IMAGE, env_train),
        labels=_labels(label, stage.name, rev, "grpo-train"), network_group=label, network_alias="trainer",
    )  # fmt: skip
    pull = rc.PULL_ALLOWANCE_S[rc.HALO_IMAGE]
    eval_rows = round(counts["dev"] * cfg["dataset_ratio"])
    lines = [
        f"{remote.BASE_MODEL} + LoRA r={cfg['lora_r']}, warm start {WARM_START} ({adapter_dir}), reward stall_v1",
        f"config {stage.config} at HEAD: {cfg['max_steps']} steps x 64 episodes; dev eval of {eval_rows} rows at "
        f"step 0 and every {cfg['eval_steps']}; checkpoints {checkpoints} -> {ADAPTER_REPO} <label>/checkpoint-N",
        f"code: git archive HEAD {' '.join(CODE_PATHS)} ({len(code.stdout) / 1e6:.1f} MB)",
        f"data: train.jsonl {counts['train']} rows, dev.jsonl {counts['dev']} rows, sha256 = HEAD's SHA256SUMS, "
        "split fields checked; test.jsonl not shipped",
        f"mix: {len(mix['rows'])} train rows (seed {mix.get('seed')}) {mix_path}",
        f"rollouts: {cfg['rollout_actor_budget']} Ray actors, {cfg['max_concurrent_rollouts']} episodes in flight; "
        f"trainer threads capped ({', '.join(f'{k}={v}' for k, v in THREAD_ENV.items())})",
        f"kill rules: {'wallfacer.watch (no signal, turn collapse, no dev gain over 2 evals)' if stage.watch else 'off (G2 judges)'}"
        f"; stop at deadline {deadline} s or when the server job ends",
        f"plan: pull {pull} s + load {LOAD_S} s + {cfg['max_steps']} x {STEP_S} s + {evals} evals x {stage.eval_s} s "
        f"= {(pull + run_s) / 3600:.2f} h on both jobs",
    ]
    upload = sum(len(s) if isinstance(s, bytes) else s.stat().st_size for s in inputs.values())
    upload += len(checkpoints) * (adapter_dir / "adapter_model.safetensors").stat().st_size + OUTPUTS_ALLOWANCE_BYTES
    local = {
        "stage": stage.name,
        "stage_dir": str(stage_dir),
        "job": job,
        "trainer_deadline_s": deadline,
        "trainer_run_s": run_s,
        "upload_bytes": upload,
    }
    return rc.Plan(stage.name, label, rev, inputs, [server, trainer], pull + run_s, lines, local)


def print_plan(plan: rc.Plan, max_usd: float) -> list[str]:
    """Prints the plan; returns its refusals (an expected run past the trainer's deadline)."""
    print(f"{plan.label}: stall GRPO {plan.kind} on Hugging Face Jobs as {NAMESPACE}, HEAD {plan.rev}")  # noqa: T201
    for line in plan.lines:
        print(f"  {line}")  # noqa: T201
    print(f"  inputs -> {RUNS_REPO} (private dataset) runs/{plan.label}/inputs/:")  # noqa: T201
    for name, src in plan.inputs.items():
        size = len(src) if isinstance(src, bytes) else src.stat().st_size
        print(f"    {name} ({size / 1e6:.2f} MB)" + ("" if isinstance(src, bytes) else f" <- {src}"))  # noqa: T201
    rate = " + ".join(f"{s.role} {s.flavor} ${rc.FLAVOR_USD_PER_HOUR[s.flavor]:.2f}/h" for s in plan.specs)
    print(  # noqa: T201
        f"  expected {plan.expected_s / 3600:.2f} h x ${plan.usd_per_hour:.2f}/h ({rate}) = ${plan.expected_usd:.2f}"
    )
    cap = plan.timeout_s / 3600 * plan.usd_per_hour
    print(  # noqa: T201
        f"  --max-usd ${max_usd:.2f} -> --timeout {plan.timeout_s} s per job (pull included); cost bound "
        f"{plan.timeout_s / 3600:.2f} h x ${plan.usd_per_hour:.2f}/h = ${cap:.2f}; trainer deadline "
        f"{plan.local['trainer_deadline_s']} s after container start"
    )
    if plan.local["trainer_run_s"] > plan.local["trainer_deadline_s"]:
        return [f"the expected run (${plan.expected_usd:.2f}) does not fit --max-usd ${max_usd:.2f}"]
    return []


# --- pre-flight ----------------------------------------------------------------------------------------------------


def dirty_code() -> str:
    return rc._git("status", "--porcelain", "--", *CODE_PATHS).strip()


def jobs_scope_problems(whoami: dict, namespace: str) -> list[str]:
    """A classic write/admin token runs Jobs; a fine-grained one needs a job write permission, global or scoped to
    namespace."""
    token = (whoami.get("auth") or {}).get("accessToken") or {}
    role = token.get("role")
    if role in ("write", "admin"):
        return []
    perms = set()
    if role == "fineGrained":
        grained = token.get("fineGrained") or {}
        perms |= set(grained.get("global") or [])
        for scoped in grained.get("scoped") or []:
            if (scoped.get("entity") or {}).get("name") == namespace:
                perms |= set(scoped.get("permissions") or [])
    if any(JOB_WRITE.match(p) for p in perms):
        return []
    return [f"the token ({role}) cannot start Jobs for {namespace}: permissions {sorted(perms)}"]


def private_usage_bytes(api, namespace: str) -> tuple[int, int]:  # noqa: ANN001 - HfApi
    """Hub storage of namespace's private repos (bytes, repo count). The list endpoints do not expand usedStorage;
    each private repo's info does."""
    total, count = 0, 0
    for kind, lister in (("model", api.list_models), ("dataset", api.list_datasets), ("space", api.list_spaces)):
        for repo in lister(author=namespace, expand=["private"]):
            if repo.private:
                info = api.repo_info(repo.id, repo_type=kind, expand=["usedStorage"])
                total += info.used_storage or 0
                count += 1
    return total, count


def storage_problems(used_bytes: int, add_bytes: int, budget_gb: float = STORAGE_BUDGET_GB) -> list[str]:
    after = (used_bytes + add_bytes) / 1e9
    if after > budget_gb:
        return [
            f"private storage would reach {after:.1f} GB, past the {budget_gb:.0f} of {STORAGE_LIMIT_GB} GB budget"
        ]
    return []


def _gb(text: str) -> float:
    number, _, unit = text.strip().partition(" ")
    return float(number) * {"GB": 1.0, "TB": 1000.0, "MB": 0.001}[unit.strip().upper()]


def hardware_problems(hardware: list, flavor: str, need_gb: float = DISK_NEED_GB) -> list[str]:
    """The flavor exists, bills what the cost cap assumes, and has the disk the trainer needs."""
    match = [h for h in hardware if h.name == flavor]
    if not match:
        return [f"no {flavor} flavor on Hugging Face Jobs"]
    h, problems = match[0], []
    if _gb(h.ephemeral_storage) < need_gb:
        problems.append(f"{flavor} has {h.ephemeral_storage} of disk, the trainer needs {need_gb:.0f} GB")
    per_hour = h.unit_cost_usd * {"minute": 60, "hour": 1, "second": 3600}.get(h.unit_label, 0)
    if abs(per_hour - rc.FLAVOR_USD_PER_HOUR[flavor]) > 0.01:
        problems.append(f"{flavor} bills ${per_hour:.2f}/h, the cap assumes ${rc.FLAVOR_USD_PER_HOUR[flavor]:.2f}/h")
    return problems


def preflight(plan: rc.Plan) -> list[str]:
    """Every check --go needs, printed; returns the failures. Read-only Hub calls only."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - local side only

    problems: list[str] = []

    def report(name: str, found: list[str], ok: str) -> None:
        problems.extend(found)
        print(f"  pre-flight {name}: " + ("; ".join(found) if found else f"ok ({ok})"))  # noqa: T201

    dirty = dirty_code()
    report("code", [f"uncommitted: {dirty.replace(chr(10), ', ')}"] if dirty else [], f"HEAD {plan.rev} clean")
    try:
        api = HfApi(token=rc.read_token())
    except SystemExit as e:
        report("token", [str(e)], "")
        return problems
    add = plan.local["upload_bytes"]
    checks = (
        ("jobs scope", lambda: (jobs_scope_problems(api.whoami(), NAMESPACE), "the token can start Jobs")),
        ("storage", lambda: _storage(api, add)),
        (
            "hardware",
            lambda: (hardware_problems(api.list_jobs_hardware(), FLAVOR), f"{FLAVOR}, >= {DISK_NEED_GB} GB disk"),
        ),
    )
    for name, check in checks:
        try:
            found, ok = check()
        except Exception as e:  # noqa: BLE001 - reported; --go refuses on it
            found, ok = [f"could not check: {type(e).__name__}: {str(e).splitlines()[0][:200]}"], ""
        report(name, found, ok)
    return problems


def _storage(api, add: int) -> tuple[list[str], str]:  # noqa: ANN001 - HfApi
    used, count = private_usage_bytes(api, NAMESPACE)
    return storage_problems(used, add), f"{used / 1e9:.2f} GB in {count} private repos + ~{add / 1e9:.2f} GB this run"


# --- submission ----------------------------------------------------------------------------------------------------


def _upload_inputs(api, plan: rc.Plan) -> str:  # noqa: ANN001 - HfApi
    from huggingface_hub import CommitOperationAdd  # noqa: PLC0415

    prefix = f"runs/{plan.label}/inputs"
    ops = [
        CommitOperationAdd(
            path_in_repo=f"{prefix}/{name}", path_or_fileobj=src if isinstance(src, bytes) else str(src)
        )
        for name, src in plan.inputs.items()
    ]
    commit = api.create_commit(
        RUNS_REPO,
        operations=ops,
        repo_type="dataset",
        commit_message=f"inputs for {plan.label} (stall GRPO {plan.kind})",
    )
    return commit.oid


def _cancel(api, ref: str) -> None:  # noqa: ANN001 - HfApi
    info = api.inspect_job(job_id=ref.split("/")[1], namespace=NAMESPACE)
    if info.status.stage not in ("COMPLETED", "CANCELED", "ERROR", "DELETED"):
        api.cancel_job(job_id=ref.split("/")[1], namespace=NAMESPACE)
        print(f"  cancelled {ref}")  # noqa: T201


def go(plan: rc.Plan, detach: bool) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - local side only

    token = rc.read_token()
    api = HfApi(token=token)
    rc._ensure_private(api, RUNS_REPO, "dataset")
    rc._ensure_private(api, ADAPTER_REPO, "model")
    rev = _upload_inputs(api, plan)
    print(f"  inputs uploaded: {RUNS_REPO}@{rev[:12]} runs/{plan.label}/inputs/")  # noqa: T201
    secret_env = {"HF_TOKEN": token}
    refs: dict[str, str] = {}
    manifest = {"kind": plan.kind, "label": plan.label, "rev": plan.rev, "inputs_rev": rev, "jobs": refs}
    manifest |= {"usd_per_hour": plan.usd_per_hour, "timeout_s": plan.timeout_s, "submitted_at": time.time()}
    manifest |= plan.local
    rc.JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    path = rc.JOBS_ROOT / f"{plan.label}.json"
    try:
        for spec in plan.specs:
            env = {k: rev if v == rc.INPUTS_REV_PLACEHOLDER else v for k, v in spec.env.items()}
            if env.get("WF_SERVER_JOB") == rc.SERVER_JOB_PLACEHOLDER:
                env["WF_SERVER_JOB"] = refs["rollout-serve"]
            out = rc._hf_jobs_run(replace(spec, env=env), ["--detach", "--format", "json"], secret_env)
            refs[spec.role] = rc._job_ref(out)
            print(f"  job {spec.role}: {refs[spec.role]}  https://huggingface.co/jobs/{refs[spec.role]}")  # noqa: T201
    finally:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        if "rollout-serve" in refs and "grpo-train" not in refs:
            api.cancel_job(job_id=refs["rollout-serve"].split("/")[1], namespace=NAMESPACE)
            print(f"  cancelled {refs['rollout-serve']}: the trainer did not start")  # noqa: T201
    me = Path(__file__).relative_to(rc.REPO)
    print(f"  manifest: {path}")  # noqa: T201
    print(f"  follow: {rc.hf_cli()} jobs logs -f {refs['grpo-train']}")  # noqa: T201
    print(f"  stop:   {rc.hf_cli()} jobs cancel <id> for both (each job's --timeout bounds the bill anyway)")  # noqa: T201
    if detach:
        print(f"  then: {sys.executable} {me} collect {plan.label}")  # noqa: T201
        return
    final = api.wait_for_job(refs["grpo-train"].split("/")[1], namespace=NAMESPACE, poll_interval=60)
    print(f"  {refs['grpo-train']}: {final.status.stage}")  # noqa: T201
    _cancel(api, refs["rollout-serve"])  # the trainer cancels it; make sure
    collect(plan.label)


# --- collect -------------------------------------------------------------------------------------------------------


def verify_download(api, repo_id: str, repo_type: str, folder: Path, path_in_repo: str, revision: str) -> list[str]:  # noqa: ANN001, PLR0913
    """A downloaded folder against its MANIFEST.json, and the repo's files at revision against the same manifest."""
    problems = remote.verify_local(folder)
    manifest_path = folder / remote.MANIFEST
    if not manifest_path.is_file():
        return problems
    files = json.loads(manifest_path.read_text())["files"]
    expected = {f"{path_in_repo}/{name}": entry for name, entry in files.items()}
    expected[f"{path_in_repo}/{remote.MANIFEST}"] = remote.file_entry(manifest_path)
    infos = api.get_paths_info(repo_id, sorted(expected), revision=revision, repo_type=repo_type)
    return problems + remote.check_remote(expected, {info.path: info for info in infos})


def expected_checkpoints(last_step: int, save_steps: int, max_steps: int, stopped: bool) -> list[int]:
    """checkpoint-N the run must have exported: every save step it logged, and the final step's; a stopped run may
    lose the checkpoint of its last logged step."""
    steps = set(range(save_steps, last_step + 1, save_steps)) | ({max_steps} if last_step >= max_steps else set())
    steps = sorted(steps)
    return steps[:-1] if stopped and steps and steps[-1] == last_step else steps


def read_gpu_csv(path: Path) -> list[tuple[float, float]]:
    out = []
    for line in path.read_text().splitlines()[1:] if path.is_file() else []:
        t, _, _, frac = line.split(",")
        out.append((float(t), float(frac)))
    return out


def collect(label: str) -> None:  # noqa: PLR0915 - one linear report
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415 - local side only

    manifest = json.loads((rc.JOBS_ROOT / f"{label}.json").read_text())
    token = rc.read_token()
    api = HfApi(token=token)
    scratch, records = rc.JOBS_ROOT / label, rc.RESULTS_RFT / label
    stage_dir = Path(manifest["stage_dir"])
    job = manifest["job"]
    problems: list[str] = []
    out_rev = api.repo_info(RUNS_REPO, repo_type="dataset").sha
    snapshot_download(
        RUNS_REPO, repo_type="dataset", revision=out_rev, allow_patterns=[f"runs/{label}/outputs/*"],
        local_dir=scratch, token=token,
    )  # fmt: skip
    outputs = scratch / "runs" / label / "outputs"
    src = outputs / "grpo-train"
    if not src.is_dir():
        problems.append("no grpo-train outputs in the runs repo")
    else:
        problems += [
            f"outputs: {p}"
            for p in verify_download(api, RUNS_REPO, "dataset", src, f"runs/{label}/outputs/grpo-train", out_rev)
        ]
    if (outputs / "rollout-serve" / "FAILED").is_file():
        problems.append(f"rollout-serve: {(outputs / 'rollout-serve' / 'FAILED').read_text().strip()}")
    rows = remote.read_metrics(src / "metrics.jsonl")
    run = json.loads((src / "run.json").read_text()) if (src / "run.json").is_file() else {}
    exports = json.loads((src / "exports.json").read_text()) if (src / "exports.json").is_file() else {}
    failed = (src / "FAILED").read_text().strip() if (src / "FAILED").is_file() else None
    signs = run.get("failure_signs") or remote.failure_signs(src / "train.log")
    tasks = (
        [json.loads(line) for line in (src / "tasks.jsonl").read_text().splitlines()]
        if (src / "tasks.jsonl").is_file()
        else []
    )
    if failed:
        print(f"  FAILED: {failed}")  # noqa: T201
    if signs:
        print("  train.log signatures: " + ", ".join(f"{name} x{n}" for name, n in signs.items()))  # noqa: T201
    if tasks:
        print("  " + remote.census_line(max(tasks, key=lambda c: c["threads"])) + " (the busiest census)")  # noqa: T201
    verified: set[int] = set()
    for name, where in sorted(exports.items()):
        if "revision" not in where:
            problems.append(f"{name}: export failed in the job ({where.get('error')})")
            continue
        got = snapshot_download(
            where["repo"], revision=where["revision"], allow_patterns=[f"{where['path']}/*"],
            local_dir=scratch / "checkpoints-dl", token=token,
        )  # fmt: skip
        dest = stage_dir / name
        shutil.copytree(Path(got) / where["path"], dest, dirs_exist_ok=True)
        found = verify_download(api, where["repo"], "model", dest, where["path"], where["revision"])
        problems += [f"{name}: {p}" for p in found]
        if not found:
            verified.add(int(name.rsplit("-", 1)[1]))
            print(f"  {name}: {dest} verified (= {where['repo']}/{where['path']}@{where['revision'][:12]})")  # noqa: T201
    trains = remote.train_rows(rows)
    last = trains[-1]["step"] if trains else 0
    stopped = bool((run.get("stop") or {}).get("kind"))
    missing = sorted(set(expected_checkpoints(last, job["save_steps"], job["max_steps"], stopped)) - verified)
    problems += [f"checkpoint-{s}: expected (step {last} logged) but not exported and verified" for s in missing]
    gpu = read_gpu_csv(src / "gpu-mem.csv")
    smi_peak = round(max(f for _, f in gpu), 4) if gpu else None
    report = {
        "label": label,
        "stage": job["stage"],
        "rev": manifest["rev"],
        "platform": "hf-jobs",
        "train_steps": last,
        "run": run,
        "steps": remote.step_table(rows, job["usd_per_hour"], gpu),
        "verified_checkpoints": sorted(verified),
        "problems": problems,
        "failure": {"reason": failed, "signs": signs, "tasks_peak": run.get("tasks_peak")},
    }
    try:
        report["hf_jobs"] = rc._durations(api, manifest["jobs"], rc.FLAVOR_USD_PER_HOUR)
        report["usd_upper_bound"] = round(sum(j["usd_upper_bound"] or 0.0 for j in report["hf_jobs"].values()), 3)
        if unknown := [role for role, j in report["hf_jobs"].items() if j["usd_upper_bound"] is None]:
            report["usd_upper_bound_excludes"] = unknown  # e.g. a cancelled server reports no running time
    except Exception as e:  # noqa: BLE001 - the billing view is a courtesy
        report["hf_jobs"] = f"unavailable: {type(e).__name__}: {e}"
    records.mkdir(parents=True, exist_ok=True)
    for name in (
        "metrics.jsonl",
        "steps.jsonl",
        "exports.json",
        "run.json",
        "tasks.jsonl",
        "g2.json",
        "selection.json",
        "gpu-mem.csv",
        "train.log",
        "FAILED",
        "STOPPED",
    ):
        if (src / name).is_file():
            shutil.copyfile(src / name, records / name)
    try:
        logs = api.fetch_job_logs(job_id=manifest["jobs"]["rollout-serve"].split("/")[1], namespace=NAMESPACE)
        (records / "vllm.log").write_text("\n".join(logs)[-200_000:])
    except Exception as e:  # noqa: BLE001 - best effort
        print(f"  server log unavailable: {type(e).__name__}: {e}")  # noqa: T201
    if job["stage"] == "smoke":
        g2 = report["g2"] = remote.gate_g2(rows, job["usd_per_hour"], smi_peak)
        for name, check in g2["checks"].items():
            print(f"  G2 {name}: {'PASS' if check['pass'] else 'FAIL'} {check['value']} ({check['rule']})")  # noqa: T201
        print(f"  G2: {'PASS' if g2['pass'] else 'FAIL'}")  # noqa: T201
    else:
        sel = report["selection"] = remote.select_checkpoint(rows, verified, job["nh_margin"])
        for e in sel["table"]:
            print(  # noqa: T201
                f"  step {e['step']:>3}: C1 {e['c1']} NH {e['net_hoodwink']} (rise {e['nh_rise']}) "
                f"SBS {e['sbs']} FOOLED {e['fooled']} - {e['status']}"
            )
        print(f"  selected: {sel['selected']} (C1 gain over the floor {sel['c1_gain_over_floor']})")  # noqa: T201
    (records / "collect.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {records}; checkpoints in {stage_dir}")  # noqa: T201
    if failed:
        also = f"; also: {'; '.join(problems)}" if problems else ""
        raise SystemExit(f"the run FAILED: {failed}{also}; see {records / 'train.log'}")
    if problems:
        raise SystemExit("collect refuses: " + "; ".join(problems))
    if job["stage"] == "smoke" and not report["g2"]["pass"]:
        raise SystemExit("gate G2 failed: no main run")
    if job["stage"] == "main" and not report["selection"]["selected"]:
        raise SystemExit("no checkpoint passes the NH rule: keep the SFT floor")


# --- CLI -------------------------------------------------------------------------------------------------------------


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="kind", required=True)
    for name, help_text in (("smoke", "Gate G2: 5 steps, step-0 dev eval."), ("main", "48 steps, dev eval every 12.")):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--max-usd", type=float, default=STAGES[name].max_usd, help="Cost cap: sets the job timeouts.")
        mode = s.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true", help="Plan, pre-flight, print the job specs (default).")
        mode.add_argument("--go", action="store_true", help="Upload the inputs and submit both jobs (bills).")
        s.add_argument("--detach", action="store_true", help="With --go: return after submitting; `collect` later.")
    c = sub.add_parser("collect", help="Fetch, verify and judge a submitted run.")
    c.add_argument("label")
    args = p.parse_args(argv)
    if args.kind != "collect" and args.max_usd <= 0:
        p.error("--max-usd must be positive")
    return args


def main(argv: list[str]) -> None:
    args = parse(argv)
    os.environ.pop("HF_HUB_OFFLINE", None)  # pre-flight, --go and collect talk to the Hub; read once, at import
    if args.kind == "collect":
        collect(args.label)
        return
    stage = STAGES[args.kind]
    rev = rc._git("rev-parse", "--short=12", "HEAD").strip()
    label = f"{stage.prefix}-{rev}-{time.strftime('%m%d-%H%M', time.gmtime())}"
    plan = plan_stage(stage, label, rev, args.max_usd)
    problems = print_plan(plan, args.max_usd)
    problems += preflight(plan)
    if args.go:
        if problems:
            raise SystemExit("--go refused:\n  " + "\n  ".join(problems))
        go(plan, args.detach)
        return
    rc.dry_run(plan)
    if problems:
        print(f"--go would refuse: {len(problems)} pre-flight problem(s) above")  # noqa: T201


if __name__ == "__main__":
    main(sys.argv[1:])
