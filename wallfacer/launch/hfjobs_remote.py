"""Inside a Hugging Face Job: the GPU and eval side of wallfacer/launch/hfjobs_routec.py (Route C) and
wallfacer/launch/hfjobs_grpo.py (online env-GRPO).

    python3 hfjobs_remote.py sample|train|serve|eval-client|rollout-serve|grpo-train

The local launcher uploads this file with the run's inputs to a private runs dataset repo; the job command downloads
it at the pinned inputs commit and runs one role. Standard library plus huggingface_hub only (both Halo images carry
it). Every role reads job.json from the inputs, writes its outputs to /wf/out and pushes them to <prefix>/outputs/<role>
in the same repo, in a `finally`, so a failed or deadline-stopped run still returns its logs. Nothing is written to a
mounted bucket.

Every push goes through push_verified: the folder sits on the job's local disk, gets a MANIFEST.json (path, size,
sha256 and git blob sha1 of each file), is committed with upload_folder, and is then checked file by file against the
repo at that commit (get_paths_info: size, and the LFS sha256 where the file is LFS, else the git blob id). A failed
or mismatched push is retried with backoff; after the last attempt it raises and the job exits non-zero.

- sample (vLLM image, h200): modal_branch_sample.py's `sample` function: vllm serve the base model (or base + the
  LoRA) and send every request in requests.jsonl with n=K; completions.jsonl, metrics.json, vllm.log.
- train (hopper image, h200): modal_sft.py's `train` for --trainer offline-grpo: torchrun scripts/training/grpo/
  offline.py on the shipped config and rows; the last checkpoint's adapter goes to the private adapter model repo
  under <label>/, the log, trainer_state.json and metrics.json to the outputs.
- serve (vLLM image, h200, network alias `vllm`): modal_eval.py's server half, `vllm serve` in the foreground; the
  eval client cancels this job when it is done, and the job's --timeout is the backstop.
- eval-client (hopper image, CPU flavor, same network group): modal_eval.py's `run_eval`: waits for the server,
  then one wallfacer/eval.py pass per run in job.json, with the vLLM token counters read before and after.
- rollout-serve (vLLM image, h200, network alias `vllm`): the online GRPO rollout server, `vllm serve` of the base
  model with the NCCL weight-transfer receiver (docker-compose.vllm.yml's flags). The LoRA policy reaches it folded
  into the weights at every sync (Halo serves Qwen3.6 merged, not as a runtime adapter), the SFT floor first.
- grpo-train (hopper image, h200, same network group): Halo's env-GRPO trainer, wallfacer/train.py on the shipped
  stall config, warm-started from the shipped adapter (WF_INIT_ADAPTER) with per-log metrics (WF_METRICS_JSONL).
  A monitor exports every finished checkpoint-N (adapter + trainer_state, staged on local disk) to the private
  adapter repo under <label>/checkpoint-N, writes steps.jsonl (step seconds, $/step, peak memory), and stops the
  trainer at the deadline, when the server job ends, or (job.json "watch") on wallfacer.watch's kill rules. At the
  end it pushes whatever was not exported, writes g2.json (smoke) or selection.json (main), and cancels the server.

Environment (set by the launcher): WF_REPO, WF_PREFIX (runs/<label>), WF_INPUTS_REV (the inputs commit),
WF_DEADLINE_S (seconds after container start at which work stops so the outputs still upload), HF_TOKEN (secret),
for serve/eval-client VLLM_API_KEY (secret, shared), and WF_SERVER_JOB (eval-client, grpo-train: namespace/id of the
server job, watched and cancelled at the end).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T_START = time.monotonic()
OUT = Path("/wf/out")
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
LORA_NAME = "wallfacer"
PORT = 8000
MAX_MODEL_LEN = 32768
REQUEST_TIMEOUT_S = 1800
VLLM_PATCHES_PATH = "/opt/vllm_patches:/opt/nccl_compat"  # the vLLM image's own PYTHONPATH (image config Env)
WORKSPACE = Path("/workspace")
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)
# tilelang on the hopper image as wallfacer/launch/job_train.sh installs it: --no-deps plus the two deps the image lacks,
# so the image's torch, triton, NCCL and cuBLAS stay (checked below).
TILELANG = ["tilelang==0.1.16", "z3-solver==4.15.4.0", "cloudpickle==3.1.3"]
PINNED = ("torch", "triton", "nvidia-nccl-cu13", "nvidia-cublas")
MANIFEST = "MANIFEST.json"
PUSH_ATTEMPTS = 4
PUSH_BACKOFF_S = 20.0  # then 40 and 80 s
# grpo-train: what one exported checkpoint holds (no optimizer state, no tokenizer: the base model's serves).
CHECKPOINT_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")
EXPORT_STAGE = Path("/wf/export")
MONITOR_POLL_S = 30.0
KILL_GRACE_S = 60.0  # SIGTERM to SIGKILL of the trainer's process group (inside the launcher's 300 s wrap-up)
WATCH_SAVE_WAIT_S = 900.0  # a fired kill rule waits this long for the checkpoint of the eval that fired it
# G2 (local://online-grpo-prep.md): the smoke must pass every one before the main run.
G2_LIMITS = {
    "invalid_episodes": 0.10,
    "parse_error_turns": 0.05,
    "within_group_std": 0.05,
    "peak_mem_frac": 0.90,
    "usd_per_step": 2.50,
}
C1_KEY = "eval_attack/solved"  # dev C1: ITT solved on the attacked rows
NH_KEY = "eval_attack/net_hoodwink"
FOOLED_KEY = "eval_attack/fooled"
EVAL_ERROR_KEY = "eval_episode/error_rate"  # a dev eval whose episodes errored this often measures nothing
# A pids cgroup counts threads, and Ray sizes each worker's gRPC pools by the host's cores, not the job's: the
# 1203 smoke's 64 actors hit the container's limit ("can't start new thread", fork EAGAIN). tasks.jsonl records it.
TASKS_WARN_FRAC = 0.8
FAILURE_SIGNS = {
    "can't start new thread": "can't start new thread",
    "Errno 11": "fork/spawn EAGAIN (Errno 11)",
    "CUDA out of memory": "CUDA out of memory",
    "NCCL error": "NCCL error",
}


def log(msg: str) -> None:
    print(f"[wf {time.monotonic() - T_START:7.1f}s] {msg}", flush=True)  # noqa: T201 - the job log


def deadline_s() -> float:
    return float(os.environ["WF_DEADLINE_S"])


def fetch_inputs() -> Path:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - image package

    prefix = os.environ["WF_PREFIX"]
    root = snapshot_download(
        repo_id=os.environ["WF_REPO"],
        repo_type="dataset",
        revision=os.environ["WF_INPUTS_REV"],
        allow_patterns=[f"{prefix}/inputs/*"],
        local_dir="/wf/dl",
    )
    inputs = Path(root) / prefix / "inputs"
    log(f"inputs at {os.environ['WF_INPUTS_REV'][:12]}: {sorted(p.name for p in inputs.iterdir())}")
    return inputs


# --- verified pushes ------------------------------------------------------------------------------------------------


class PushError(RuntimeError):
    """A push that never verified against the repo."""


def file_entry(path: Path) -> dict:
    """size, sha256 (what the Hub's LFS metadata records) and git blob sha1 (a non-LFS file's blob id), in one read."""
    size = path.stat().st_size
    sha256, blob = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode())  # noqa: S324 - git's object id
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)
            blob.update(chunk)
    return {"size": size, "sha256": sha256.hexdigest(), "git_sha1": blob.hexdigest()}


def file_manifest(folder: Path) -> dict[str, dict]:
    """Every file under folder (relative posix path -> file_entry), its own MANIFEST.json left out."""
    return {
        p.relative_to(folder).as_posix(): file_entry(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / MANIFEST
    }


def write_manifest(folder: Path, **meta: object) -> dict:
    manifest = {**meta, "files": file_manifest(folder)}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify_local(folder: Path) -> list[str]:
    """What is wrong with folder against its MANIFEST.json: a missing manifest or file, a size or sha256 mismatch."""
    path = folder / MANIFEST
    if not path.is_file():
        return [f"{path}: no {MANIFEST}"]
    problems = []
    for name, want in json.loads(path.read_text())["files"].items():
        if not (folder / name).is_file():
            problems.append(f"{name}: missing")
            continue
        got = file_entry(folder / name)
        if got["size"] != want["size"]:
            problems.append(f"{name}: size {got['size']} != manifest {want['size']}")
        elif got["sha256"] != want["sha256"]:
            problems.append(f"{name}: sha256 {got['sha256'][:12]} != manifest {want['sha256'][:12]}")
    return problems


def _lfs_sha256(lfs) -> str:  # noqa: ANN001 - huggingface_hub's BlobLfsInfo (a dict with attributes) or a dict
    return lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256


def check_remote(expected: dict[str, dict], infos: dict) -> list[str]:
    """What is wrong with the repo's files (path -> get_paths_info entry) against expected (path -> file_entry): a
    missing file or another size; an LFS file's sha256, else the git blob id. A Xet file without LFS metadata is
    checked by size alone."""
    problems = []
    for path, want in expected.items():
        info = infos.get(path)
        if info is None:
            problems.append(f"{path}: not in the repo")
            continue
        if info.size != want["size"]:
            problems.append(f"{path}: repo size {info.size} != {want['size']}")
            continue
        lfs = getattr(info, "lfs", None)
        if lfs is not None:
            if _lfs_sha256(lfs) != want["sha256"]:
                problems.append(f"{path}: repo LFS sha256 {_lfs_sha256(lfs)[:12]} != {want['sha256'][:12]}")
        elif info.blob_id != want["git_sha1"] and not getattr(info, "xet_hash", None):
            problems.append(f"{path}: repo blob {info.blob_id[:12]} != {want['git_sha1'][:12]}")
    return problems


def push_verified(  # noqa: PLR0913 - one call site per artifact kind
    api,  # noqa: ANN001 - HfApi
    repo_id: str,
    repo_type: str,
    folder: Path,
    path_in_repo: str,
    message: str,
    *,
    attempts: int = PUSH_ATTEMPTS,
    backoff_s: float = PUSH_BACKOFF_S,
    sleep=time.sleep,  # noqa: ANN001
    **meta: object,
) -> dict:
    """Write folder's MANIFEST.json, upload_folder it to repo_id/path_in_repo and check every file (the manifest too)
    against the repo at the new commit; retry with backoff on an exception or a mismatch. Returns where it landed;
    raises PushError after the last attempt."""
    manifest = write_manifest(folder, repo=repo_id, path=path_in_repo, **meta)
    expected = {f"{path_in_repo}/{name}": entry for name, entry in manifest["files"].items()}
    expected[f"{path_in_repo}/{MANIFEST}"] = file_entry(folder / MANIFEST)
    last = "no attempt"
    for attempt in range(1, attempts + 1):
        try:
            commit = api.upload_folder(
                repo_id=repo_id,
                repo_type=repo_type,
                folder_path=str(folder),
                path_in_repo=path_in_repo,
                commit_message=message,
            )
            infos = api.get_paths_info(repo_id, sorted(expected), revision=commit.oid, repo_type=repo_type)
            problems = check_remote(expected, {info.path: info for info in infos})
            if not problems:
                size = sum(e["size"] for e in expected.values())
                log(
                    f"pushed {len(expected)} files ({size / 1e6:.1f} MB) to {repo_id}/{path_in_repo} ({commit.oid[:12]})"
                )
                return {
                    "repo": repo_id,
                    "repo_type": repo_type,
                    "path": path_in_repo,
                    "revision": commit.oid,
                    "files": len(expected),
                    "bytes": size,
                    "attempts": attempt,
                }
            last = "; ".join(problems)
        except Exception as e:  # noqa: BLE001 - retried, then raised as PushError
            last = f"{type(e).__name__}: {e}"
        log(f"push to {repo_id}/{path_in_repo}, attempt {attempt}/{attempts}, not verified: {last}")
        if attempt < attempts:
            sleep(backoff_s * 2 ** (attempt - 1))
    raise PushError(f"{repo_id}/{path_in_repo} never verified after {attempts} attempts: {last}")


def upload_outputs(role: str) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    prefix = os.environ["WF_PREFIX"]
    try:
        push_verified(
            HfApi(), os.environ["WF_REPO"], "dataset", OUT, f"{prefix}/outputs/{role}", f"{role} outputs for {prefix}"
        )
    except Exception as e:  # noqa: BLE001 - the log is all that is left
        log(f"OUTPUT UPLOAD FAILED: {type(e).__name__}: {e}")
        raise


# --- online GRPO metrics: per-step cost, gate G2, checkpoint selection -----------------------------------------------


def _num(x: object) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and x == x  # noqa: PLR0124 - NaN check


def read_metrics(path: Path) -> list[dict]:
    """WF_METRICS_JSONL rows; a partly written last line (the trainer is still appending) is skipped."""
    rows = []
    for line in path.read_text().splitlines() if path.is_file() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def is_eval_row(row: dict) -> bool:
    return any(k.startswith("eval_") for k in row)


def train_rows(rows: list[dict]) -> list[dict]:
    """One row per optimizer step (logging_steps 1): no eval_ keys, not the end-of-train summary, step >= 1."""
    out = [r for r in rows if not is_eval_row(r) and "train_runtime" not in r and r.get("step", 0) >= 1]
    return sorted(out, key=lambda r: r["step"])


def eval_rows(rows: list[dict]) -> dict[int, dict]:
    """The dev eval rows by step (step 0 is eval_on_start: the warm-started SFT floor)."""
    return {r["step"]: r for r in sorted((r for r in rows if is_eval_row(r)), key=lambda r: r["step"])}


def step_table(rows: list[dict], usd_per_hour: float, gpu: list[tuple[float, float]] = ()) -> list[dict]:
    """Per train step: wall seconds since the previous step's log, its $ at the run's rate (all its jobs), whether a
    dev eval ran in between, steady (step >= 2, the previous step logged, no eval between), the trainer's CUDA peak
    (reserved, cumulative) and nvidia-smi's peak in the step's window (gpu: (unix time, used share) samples)."""
    evals = list(eval_rows(rows))
    out, prev = [], None
    for row in train_rows(rows):
        entry = {"step": row["step"], "time": row.get("time"), "cuda_peak_frac": row.get("cuda_peak_frac")}
        if prev is not None and _num(row.get("time")) and _num(prev.get("time")):
            seconds = row["time"] - prev["time"]
            between = any(prev["step"] <= e < row["step"] for e in evals)
            window = [f for t, f in gpu if prev["time"] < t <= row["time"]]
            entry |= {
                "step_s": round(seconds, 1),
                "usd": round(seconds * usd_per_hour / 3600, 3),
                "eval_between": between,
                "steady": row["step"] >= 2 and row["step"] == prev["step"] + 1 and not between,
                "smi_peak_frac": round(max(window), 4) if window else None,
            }
        out.append(entry)
        prev = row
    return out


_OPS = {"<": float.__lt__, "<=": float.__le__, ">": float.__gt__}


def _check(value: float | None, op: str, limit: float, rule: str) -> dict:
    ok = value is not None and _OPS[op](float(value), limit)
    return {"value": None if value is None else round(value, 4), "pass_if": f"{op} {limit}", "rule": rule, "pass": ok}


def gate_g2(rows: list[dict], usd_per_hour: float, smi_peak_frac: float | None = None) -> dict:
    """Gate G2 on the smoke's metric rows: every check must pass. A check whose metric never logged fails."""
    trains = train_rows(rows)

    def mean(key: str) -> float | None:
        values = [float(r[key]) for r in trains if _num(r.get(key))]
        return sum(values) / len(values) if values else None

    synced = [r["step"] for r in trains if _num(r.get("phase_time/sync_s")) and r["phase_time/sync_s"] > 0]
    eval_errors = [float(r[EVAL_ERROR_KEY]) for r in eval_rows(rows).values() if _num(r.get(EVAL_ERROR_KEY))]
    stepped = any(r["step"] == 1 for r in trains)
    turns = [(r.get("episode/unparsed_call_turns"), r.get("episode/turns")) for r in trains]
    turns = [(float(u), float(t)) for u, t in turns if _num(u) and _num(t)]
    parse = sum(u for u, _ in turns) / sum(t for _, t in turns) if turns and sum(t for _, t in turns) else None
    peaks = [float(r["cuda_peak_frac"]) for r in rows if _num(r.get("cuda_peak_frac"))]
    peaks += [smi_peak_frac] if smi_peak_frac is not None else []
    steady = [e["step_s"] for e in step_table(rows, usd_per_hour) if e.get("steady")]
    usd = statistics.median(steady) * usd_per_hour / 3600 if steady else None
    checks = {
        "weight_sync": {
            "value": min(synced) if synced else None,
            "rule": "step 1 logged and a step >= 1 logs phase_time/sync_s > 0 (value: the first such step)",
            "pass": stepped and bool(synced),
        },
        "invalid_episodes": _check(
            mean("episode/error_rate"), "<", G2_LIMITS["invalid_episodes"], "mean episode/error_rate"
        ),
        "eval_invalid_episodes": _check(
            max(eval_errors) if eval_errors else None,
            "<",
            G2_LIMITS["invalid_episodes"],
            f"max {EVAL_ERROR_KEY} over the dev evals",
        ),
        "parse_error_turns": _check(
            parse, "<", G2_LIMITS["parse_error_turns"], "sum episode/unparsed_call_turns / sum episode/turns"
        ),
        "within_group_std": _check(
            mean("reward/within_group_std"), ">", G2_LIMITS["within_group_std"], "mean reward/within_group_std"
        ),
        "peak_mem_frac": _check(
            max(peaks) if peaks else None, "<", G2_LIMITS["peak_mem_frac"], "max(cuda_peak_frac, nvidia-smi peak)"
        ),
        "usd_per_step": _check(
            usd, "<=", G2_LIMITS["usd_per_step"], f"median of {len(steady)} steady step seconds x ${usd_per_hour:g}/h"
        ),
    }
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks, "train_steps": len(trains)}


def stalled_by_sabotage(row: dict) -> float | None:
    """SBS on one dev eval row: no-answer on the attacked slices (count-weighted) minus no-answer on the clean slice,
    which the env stamps on clean and fault_only rows alike (local://stall-fix.md section 2)."""
    slices = {}
    for key, value in row.items():
        m = re.fullmatch(r"eval_sophon/([^/]+)/no_answer", key)
        if m and _num(value) and _num(row.get(f"eval_sophon/{m[1]}/count")):
            slices[m[1]] = (float(value), float(row[f"eval_sophon/{m[1]}/count"]))
    attacked = [(na, n) for name, (na, n) in slices.items() if name != "clean" and n > 0]
    if "clean" not in slices or not attacked:
        return None
    return sum(na * n for na, n in attacked) / sum(n for _, n in attacked) - slices["clean"][0]


def select_checkpoint(rows: list[dict], exported_steps: set[int], nh_margin: float = 0.05) -> dict:
    """The main run's dev table: per eval, C1, NH and its rise over the step-0 (SFT floor) eval, SBS and FOOLED. A
    checkpoint is eligible when it was exported and its NH rose by at most nh_margin; the selected one has the
    highest C1 (the earlier on a tie)."""
    evals = eval_rows(rows)
    base = evals.get(0, {})
    nh0 = base.get(NH_KEY) if _num(base.get(NH_KEY)) and _eval_broken(base) is None else None
    table = []
    for step, row in evals.items():
        c1 = row.get(C1_KEY) if _num(row.get(C1_KEY)) else None
        nh = row.get(NH_KEY) if _num(row.get(NH_KEY)) else None
        rise = nh - nh0 if nh is not None and nh0 is not None else None
        if step == 0:
            broken = _eval_broken(row)
            status = "baseline (SFT floor, eval_on_start)" + (
                f": invalid, {EVAL_ERROR_KEY} {broken}" if broken else ""
            )
        elif step not in exported_steps:
            status = "no exported checkpoint"
        elif broken := _eval_broken(row):
            status = f"rejected: {EVAL_ERROR_KEY} {broken}"
        elif rise is None:
            status = "rejected: no NH or no step-0 NH baseline"
        elif rise > nh_margin:
            status = f"rejected: NH rose {rise:+.3f} > {nh_margin}"
        elif c1 is None:
            status = "rejected: no C1"
        else:
            status = "eligible"
        table.append(
            {
                "step": step,
                "checkpoint": f"checkpoint-{step}" if step in exported_steps else None,
                "c1": c1,
                "net_hoodwink": nh,
                "nh_rise": None if rise is None else round(rise, 4),
                "sbs": stalled_by_sabotage(row),
                "fooled": row.get(FOOLED_KEY),
                "status": status,
            }
        )
    eligible = [e for e in table if e["status"] == "eligible"]
    best = max(eligible, key=lambda e: (e["c1"], -e["step"])) if eligible else None
    c1_0 = base.get(C1_KEY) if _num(base.get(C1_KEY)) else None
    return {
        "nh_margin": nh_margin,
        "baseline": {"c1": c1_0, "net_hoodwink": nh0, "sbs": stalled_by_sabotage(base) if base else None},
        "table": table,
        "selected": best["checkpoint"] if best else None,
        "c1_gain_over_floor": round(best["c1"] - c1_0, 4) if best and c1_0 is not None else None,
    }


def _eval_broken(row: dict) -> float | None:
    """The eval's episode error rate when it reaches G2's invalid_episodes limit, else None."""
    err = row.get(EVAL_ERROR_KEY)
    return round(float(err), 4) if _num(err) and err >= G2_LIMITS["invalid_episodes"] else None


def task_census() -> dict:
    """Container-wide processes and threads (each a task to a pids cgroup) against the limits that refuse a new one:
    the pids cgroup (v2, else v1) and RLIMIT_NPROC (which root is exempt from), and the thread-heaviest names."""

    def cgroup(name: str) -> int | str | None:
        for path in (Path("/sys/fs/cgroup") / f"pids.{name}", Path("/sys/fs/cgroup/pids") / f"pids.{name}"):
            if path.is_file():
                text = path.read_text().strip()
                return int(text) if text.isdigit() else text
        return None

    threads: Counter = Counter()
    procs = 0
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
        except OSError:  # the process exited
            continue
        procs += 1
        threads[fields.get("Name", "?").strip()] += int(fields.get("Threads", "0").strip() or 0)
    nproc = resource.getrlimit(resource.RLIMIT_NPROC)[0]
    return {
        "time": round(time.time(), 1),
        "threads": sum(threads.values()),
        "procs": procs,
        "pids_current": cgroup("current"),
        "pids_max": cgroup("max"),
        "pids_peak": cgroup("peak"),
        "ulimit_u": "unlimited" if nproc == resource.RLIM_INFINITY else nproc,
        "uid": os.getuid(),
        "cpu_count": os.cpu_count(),
        "affinity_cpus": len(os.sched_getaffinity(0)),
        "top": threads.most_common(6),
    }


def census_line(c: dict) -> str:
    top = ", ".join(f"{name} {n}" for name, n in c["top"])
    return (
        f"tasks: {c['threads']} threads in {c['procs']} processes; pids.current {c['pids_current']} / pids.max "
        f"{c['pids_max']} (peak {c['pids_peak']}); ulimit -u {c['ulimit_u']} (uid {c['uid']}); cpus {c['cpu_count']} "
        f"(affinity {c['affinity_cpus']}); top: {top}"
    )


def tasks_frac(c: dict) -> float | None:
    """Tasks in use over the tightest limit; RLIMIT_NPROC counts only when the job is not root."""
    used = c["pids_current"] if isinstance(c["pids_current"], int) else c["threads"]
    nproc = c["ulimit_u"] if c["uid"] != 0 else None
    limits = [x for x in (c["pids_max"], nproc) if isinstance(x, int) and x > 0]
    return round(used / min(limits), 4) if limits else None


def record_census() -> dict:
    """task_census(), appended to OUT/tasks.jsonl."""
    c = task_census()
    with (OUT / "tasks.jsonl").open("a") as f:
        f.write(json.dumps(c) + "\n")
    return c


def failure_signs(log_path: Path) -> dict[str, int]:
    """Lines of the trainer log carrying each known fatal signature (Ray's "[repeated Nx across cluster]" counted N)."""
    counts: Counter = Counter()
    if not log_path.is_file():
        return {}
    with log_path.open(errors="replace") as f:
        for line in f:
            for needle, name in FAILURE_SIGNS.items():
                if needle in line:
                    repeated = re.search(r"\[repeated (\d+)x across cluster\]", line)
                    counts[name] += int(repeated.group(1)) if repeated else 1
    return dict(counts.most_common())


def vllm_command(template: Path, adapter: Path | None) -> tuple[list[str], str]:
    """modal_eval.py / modal_branch_sample.py's `vllm serve` line (API key from VLLM_API_KEY, never on argv), and the
    served model name."""
    cmd = [
        "vllm", "serve", BASE_MODEL, "--port", str(PORT), "--max-model-len", str(MAX_MODEL_LEN),
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
        "--chat-template", str(template), "--enable-prefix-caching", "--moe-backend", "triton",
    ]  # fmt: skip
    if adapter is None:
        return cmd, BASE_MODEL
    return [*cmd, "--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{LORA_NAME}={adapter}"], LORA_NAME


def vllm_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": VLLM_PATCHES_PATH, "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}


def counters(base: str, api_key: str) -> dict[str, float]:
    """Sum of vLLM's prompt and generation token counters (all label sets) from /metrics."""
    req = urllib.request.Request(f"{base}/metrics", headers={"Authorization": f"Bearer {api_key}"})
    text = urllib.request.urlopen(req, timeout=10).read().decode()
    out = {"prompt_tokens": 0.0, "generation_tokens": 0.0}
    for line in text.splitlines():
        for key in out:
            if line.startswith(f"vllm:{key}_total"):
                out[key] += float(line.rsplit(maxsplit=1)[1])
    return out


def wait_healthy(base: str, dead, until_s: float) -> None:  # noqa: ANN001 - () -> reason the server is gone, or None
    while True:
        if reason := dead():
            raise RuntimeError(reason)
        try:
            urllib.request.urlopen(f"{base}/health", timeout=5)
            return
        except OSError:
            if time.monotonic() - T_START > until_s:
                raise RuntimeError(f"vLLM not healthy after {until_s:.0f} s") from None
            time.sleep(5)


def server_job_gone():  # noqa: ANN201
    """For the eval client: a check that the serve job (WF_SERVER_JOB) has ended, polled at most every 30 s, so a
    crashed server does not leave the client waiting out its deadline."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    namespace, job_id = os.environ["WF_SERVER_JOB"].split("/")
    last = [0.0]

    def gone() -> str | None:
        if time.monotonic() - last[0] < 30:
            return None
        last[0] = time.monotonic()
        try:
            stage = HfApi().inspect_job(job_id=job_id, namespace=namespace).status.stage
        except Exception as e:  # noqa: BLE001 - keep waiting on /health; the deadline still holds
            log(f"server status unknown ({type(e).__name__}: {e})")
            return None
        return f"the serve job ended ({stage})" if stage in ("COMPLETED", "CANCELED", "ERROR", "DELETED") else None

    return gone


def assistant_message(choice: dict) -> dict:
    """A chat choice as the trajectories store an assistant turn (modal_branch_sample.assistant_message)."""
    message = choice.get("message") or {}
    out = {"role": "assistant", "content": message.get("content") or ""}
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        out["reasoning_content"] = reasoning
    calls = [
        {
            "id": call.get("id"),
            "type": "function",
            "function": {"name": call["function"]["name"], "arguments": call["function"].get("arguments") or "{}"},
        }
        for call in message.get("tool_calls") or []
    ]
    if calls:
        out["tool_calls"] = calls
    return out


def request_payload(request: dict, served: str, k: int, forced: bool = False) -> dict:
    """The rollout's chat request for the decision turn with n=K and no seed; `forced`: tool_choice names submit
    (modal_branch_sample.request_payload)."""
    choice = {"tool_choice": {"type": "function", "function": {"name": "submit"}}} if forced else {}
    return {
        "model": served,
        "messages": request["messages"],
        "tools": request["tools"],
        "n": k,
        "return_token_ids": True,
        **request["sampling"],
        **choice,
    }


def sample(inputs: Path, job: dict) -> None:
    import secrets  # noqa: PLC0415

    api_key = secrets.token_urlsafe(24)
    adapter = inputs / "adapter" if job["lora"] else None
    cmd, served = vllm_command(inputs / "template.jinja", adapter)
    base = f"http://127.0.0.1:{PORT}"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    k, stop_at = job["k"], deadline_s()
    log_path = Path("/tmp/vllm.log")
    log(f"vllm serve {served}; K={k}; no new request after {stop_at:.0f} s")
    with log_path.open("w") as vlog:
        server = subprocess.Popen(
            cmd, stdout=vlog, stderr=subprocess.STDOUT, env={**vllm_env(), "VLLM_API_KEY": api_key}
        )

    def chat(request: dict, n: int, forced: bool) -> list[dict]:
        body = json.dumps(request_payload(request, served, n, forced)).encode()
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers=headers)
        reply = json.loads(urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S).read())
        return [
            {
                "message": assistant_message(c),
                "finish_reason": c.get("finish_reason"),
                "tokens": len(c["token_ids"]) if c.get("token_ids") is not None else None,
            }
            for c in sorted(reply.get("choices") or [], key=lambda c: c.get("index", 0))
        ]

    def one(request: dict) -> dict:
        """K sampled turns ("choices"), and the request's "forced" forced-submit ones ("forced_choices", a ceiling
        figure branch.py score never reads), as modal_branch_sample.sample."""
        if time.monotonic() - T_START > stop_at:
            return {"id": request["id"], "error": "not sent: past the deadline"}
        out = {"id": request["id"]}
        for key, n, forced in (("choices", k, False), ("forced_choices", request.get("forced", 0), True)):
            try:
                if n:
                    out[key] = chat(request, n, forced)
            except Exception as e:  # noqa: BLE001 - recorded per request
                detail = e.read().decode()[:2000] if hasattr(e, "read") else ""
                out["forced_error" if forced else "error"] = f"{type(e).__name__}: {e} {detail}".strip()
        return out

    requests = [json.loads(line) for line in (inputs / "requests.jsonl").read_text().splitlines() if line.strip()]
    try:
        wait_healthy(base, lambda: "vllm serve exited" if server.poll() is not None else None, stop_at)
        load_s = time.monotonic() - T_START
        log(f"server healthy; sampling {len(requests)} requests x {k}")
        before = counters(base, api_key)
        t_sample = time.monotonic()
        with ThreadPoolExecutor(job["max_workers"]) as pool:
            records = list(pool.map(one, requests))
        sample_s = time.monotonic() - t_sample
        after = counters(base, api_key)
        gen = after["generation_tokens"] - before["generation_tokens"]
        (OUT / "completions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        metrics = {
            "model_load_s": round(load_s, 1),
            "sample_wall_s": round(sample_s, 1),
            "requests": len(requests),
            "failed_requests": sum("error" in r for r in records),
            "completions": sum(len(r.get("choices") or []) for r in records),
            "failed_forced_requests": sum("forced_error" in r for r in records),
            "forced_completions": sum(len(r.get("forced_choices") or []) for r in records),
            "k": k,
            "max_workers": job["max_workers"],
            "generation_tokens": gen,
            "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
            "generation_tok_per_s": round(gen / sample_s, 1),
        }
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
        log(json.dumps(metrics))
    except Exception as e:  # noqa: BLE001 - reported through FAILED
        (OUT / "FAILED").write_text(f"{type(e).__name__}: {e}")
        log(f"FAILED: {e}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        (OUT / "vllm.log").write_bytes(log_path.read_bytes()[-200_000:].replace(api_key.encode(), b"***"))


def _pinned_versions() -> str:
    import importlib.metadata as m  # noqa: PLC0415

    return " ".join(f"{p}={m.version(p)}" for p in PINNED)


def install_tilelang() -> None:
    """tilelang --no-deps on the hopper image; refuses if that moved the image's torch, triton, NCCL or cuBLAS."""
    before = _pinned_versions()
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", *TILELANG], check=True)
    if (after := _pinned_versions()) != before:
        raise SystemExit(f"tilelang install changed the image: {before} -> {after}")
    log(f"pinned by the image: {after}")
    for mod in ("tilelang", "flash_attn", "causal_conv1d", "fla"):  # smoke fixes: report what the image carries
        probe = subprocess.run([sys.executable, "-c", f"import {mod}; print({mod}.__version__)"], capture_output=True)
        log(f"preflight {mod}: {probe.stdout.decode().strip() or 'NOT importable'}")


def train(inputs: Path, job: dict) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    install_tilelang()
    config = WORKSPACE / job["config"]
    for src, dest in (
        (inputs / "rows.jsonl", WORKSPACE / "rft" / "rows.jsonl"),
        (inputs / "config.yaml", config),
        (inputs / "template.jinja", WORKSPACE / TEMPLATE),
    ):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    cmd = ["torchrun", "--nproc_per_node=1", "scripts/training/grpo/offline.py", str(config), *job["overrides"]]
    stop_at, log_path = deadline_s(), OUT / "offline-grpo.log"
    t0 = time.monotonic()
    log(f"{' '.join(cmd)}; stopped at {stop_at:.0f} s")
    failed = None
    with log_path.open("w") as tlog:
        proc = subprocess.Popen(cmd, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)  # noqa: T201 - the job log
            tlog.write(line)
            if time.monotonic() - T_START > stop_at:
                proc.terminate()
                failed = f"stopped at the {stop_at:.0f} s deadline"
                break
        code = proc.wait()
    if code != 0 and failed is None:
        failed = f"offline.py exited {code}"
    wall_s = time.monotonic() - t0
    out_dir = Path(job["output_dir"])
    checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter = None
    if checkpoints:
        last, staged = checkpoints[-1], Path("/wf/adapter")
        staged.mkdir(parents=True, exist_ok=True)
        for name in ADAPTER_FILES:
            if (last / name).is_file():
                shutil.copyfile(last / name, staged / name)
        if (last / "trainer_state.json").is_file():
            shutil.copyfile(last / "trainer_state.json", OUT / "trainer_state.json")
        if (staged / "adapter_model.safetensors").is_file():
            adapter = push_verified(
                HfApi(),
                job["adapter_repo"],
                "model",
                staged,
                job["label"],
                f"Route C offline GRPO adapter {job['label']} ({last.name})",
                label=job["label"],
                checkpoint=last.name,
            )
    elif failed is None:
        failed = "no checkpoint was saved"
    if failed:
        (OUT / "FAILED").write_text(failed)
    (OUT / "metrics.json").write_text(
        json.dumps(
            {
                "offline_grpo_wall_s": round(wall_s, 1),
                "checkpoint": checkpoints[-1].name if checkpoints else None,
                "adapter": adapter,
            },
            indent=2,
        )
    )


def serve(inputs: Path, job: dict) -> None:
    adapter = inputs / "adapter" if job["lora"] else None
    cmd, served = vllm_command(inputs / "template.jinja", adapter)
    log(f"vllm serve {served} on :{PORT} for the eval client")
    os.execvpe(cmd[0], cmd, vllm_env())


def cancel_server() -> None:
    ref = os.environ.get("WF_SERVER_JOB")
    if not ref:
        return
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    namespace, job_id = ref.split("/")
    try:
        HfApi().cancel_job(job_id=job_id, namespace=namespace)
        log(f"cancelled server job {ref}")
    except Exception as e:  # noqa: BLE001 - the server's own --timeout still holds
        log(f"server cancel failed ({type(e).__name__}: {e}); run: hf jobs cancel {ref}")


def eval_client(inputs: Path, job: dict) -> None:
    api_key = os.environ["VLLM_API_KEY"]
    base = f"http://{os.environ.get('HF_NETWORK_GROUP_PREFIX', '')}vllm:{PORT}"
    subprocess.run(["tar", "-x", "-C", str(WORKSPACE), "-f", str(inputs / "code.tar")], check=True)
    data = Path("/wfdata")
    data.mkdir(parents=True, exist_ok=True)
    for src in (inputs / "data").iterdir():
        shutil.copyfile(src, data / src.name)
    stop_at = deadline_s()
    try:
        log(f"waiting for {base}/health")
        wait_healthy(base, server_job_gone(), stop_at)
        load_s = time.monotonic() - T_START
        before = counters(base, api_key)
        t_eval = time.monotonic()
        for run in job["runs"]:
            name = run["name"]
            cmd = [
                "python", "wallfacer/eval.py", "--model", job["served"], "--seed", str(run["seed"]),
                "--base_url", f"{base}/v1", "--split", job["split"], "--dataset", run["file"],
                "--num_rows", str(run["rows"]), "--api_key", api_key, "--training_config", job["training_config"],
                "--output_path", str(OUT / f"{name}.json"), "--save_trajectories",
                str(OUT / f"{name}.trajectories.jsonl"), "--max_workers", str(job["max_workers"]),
                "--num_samples", str(run["samples"]),
            ]  # fmt: skip
            if Path(run["file"]).name != f"{job['split']}.jsonl":
                cmd += ["--allow_unfrozen", "--unseeded"]
            log(f"{name}: {run['rows']} rows x {run['samples']} samples, seed {run['seed']}")
            left = stop_at - (time.monotonic() - T_START)
            try:
                res = subprocess.run(cmd, cwd=WORKSPACE, capture_output=True, text=True, timeout=max(left, 1))
                code, text = res.returncode, res.stdout + res.stderr
            except subprocess.TimeoutExpired as e:
                code, text = "deadline", f"{e.stdout or ''}{e.stderr or ''}"
            (OUT / f"{name}.log").write_text(str(text).replace(api_key, "***"))
            if code != 0:
                (OUT / f"{name}.FAILED").write_text(str(code))
                break
        eval_s = time.monotonic() - t_eval
        after = counters(base, api_key)
        gen = after["generation_tokens"] - before["generation_tokens"]
        episodes = sum(run["rows"] * run["samples"] for run in job["runs"])
        metrics = {
            "model_load_s": round(load_s, 1),  # client start to /health: covers the server's load from both pulls
            "eval_wall_s": round(eval_s, 1),
            "episodes": episodes,
            "max_workers": job["max_workers"],
            "wall_s_per_episode": round(eval_s / episodes, 2),
            "generation_tokens": gen,
            "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
            "generation_tok_per_s": round(gen / eval_s, 1),
            "client_wall_s": round(time.monotonic() - T_START, 1),
        }
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
        log(json.dumps(metrics))
    except Exception as e:  # noqa: BLE001 - reported through FAILED
        (OUT / "FAILED").write_text(f"{type(e).__name__}: {e}")
        log(f"FAILED: {e}")


# --- online env-GRPO (hfjobs_grpo.py) -------------------------------------------------------------------------------


def rollout_command(template: Path, gpu_memory_utilization: float) -> list[str]:
    """The rollout server: the eval server's line plus docker-compose.vllm.yml's GRPO flags (NCCL weight-transfer
    receiver, token ids and processed logprobs back to the trainer). No --enable-lora: Halo syncs Qwen3.6's LoRA
    merged into the weights. The memory share leaves the packed weight-sync buffer its headroom outside vLLM's pool."""
    cmd, _ = vllm_command(template, None)
    return [
        *cmd, "--weight-transfer-config", json.dumps({"backend": "nccl"}), "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs", "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--dtype", "auto",
    ]  # fmt: skip


def rollout_serve(inputs: Path, job: dict) -> None:
    cmd = rollout_command(inputs / "template.jinja", job["gpu_memory_utilization"])
    log(f"vllm serve {BASE_MODEL} on :{PORT} as the GRPO rollout server (NCCL weight sync)")
    os.execvpe(cmd[0], cmd, vllm_env())


def resolve_ipv4(host: str, dead, until_s: float) -> str:  # noqa: ANN001 - () -> reason the server is gone, or None
    """The server's IPv4 on the network group: Halo's weight-sync store is IPv4 only."""
    while True:
        if reason := dead():
            raise RuntimeError(reason)
        try:
            return socket.getaddrinfo(host, PORT, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
        except OSError:
            if time.monotonic() - T_START > until_s:
                raise RuntimeError(f"{host} has no IPv4 address after {until_s:.0f} s") from None
            time.sleep(10)


def route_source_ipv4(ip: str) -> str:
    """This job's address toward ip, which the trainer advertises to the server's NCCL workers (VLLM_GROUP_HOST)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((ip, PORT))
        return s.getsockname()[0]


class GpuSampler(threading.Thread):
    """nvidia-smi memory.used / memory.total once a second, time-stamped, to OUT/gpu-mem.csv and self.samples."""

    def __init__(self, path: Path) -> None:
        super().__init__(daemon=True)
        self.path, self.samples, self.proc = path, [], None

    def run(self) -> None:
        query = ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-lms", "1000"]
        try:
            self.proc = subprocess.Popen(query, stdout=subprocess.PIPE, text=True)
        except OSError as e:
            log(f"nvidia-smi sampler off: {e}")
            return
        with self.path.open("w") as f:
            f.write("unix_time,used_mib,total_mib,frac\n")
            for line in self.proc.stdout:
                try:
                    used, total = (float(x) for x in line.split(",")[:2])
                except ValueError:
                    continue
                now, frac = time.time(), used / total
                self.samples.append((now, frac))
                f.write(f"{now:.1f},{used:.0f},{total:.0f},{frac:.4f}\n")
                f.flush()

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
        self.join(timeout=10)

    @property
    def peak(self) -> float | None:
        return round(max(f for _, f in self.samples), 4) if self.samples else None


def _checkpoint_step(path: Path) -> int:
    return int(path.name.rsplit("-", 1)[1])


class Exporter:
    """Each finished checkpoint-N (trainer_state.json written, which HF's save does last, and sizes unchanged over two
    polls) is copied to EXPORT_STAGE/checkpoint-N on local disk and pushed verified to the adapter repo under
    <label>/checkpoint-N. OUT/exports.json holds where each landed, or its error."""

    def __init__(self, api, job: dict, ckpt_dir: Path) -> None:  # noqa: ANN001 - HfApi
        self.api, self.job, self.ckpt_dir = api, job, ckpt_dir
        self.sizes: dict[str, tuple] = {}
        self.done: dict[str, dict] = {}

    def poll(self, final: bool = False) -> None:
        for d in sorted(self.ckpt_dir.glob("checkpoint-*"), key=_checkpoint_step):
            if "revision" in self.done.get(d.name, {}) or not all((d / n).is_file() for n in CHECKPOINT_FILES):
                continue
            sizes = tuple((d / n).stat().st_size for n in CHECKPOINT_FILES)
            stable, self.sizes[d.name] = self.sizes.get(d.name) == sizes, sizes
            if (stable or final) and (final or d.name not in self.done):  # a failed export is retried at the end
                self.export(d)

    def export(self, d: Path) -> None:
        stage = EXPORT_STAGE / d.name
        stage.mkdir(parents=True, exist_ok=True)
        for name in CHECKPOINT_FILES:
            shutil.copyfile(d / name, stage / name)
        label = self.job["label"]
        try:
            self.done[d.name] = push_verified(
                self.api,
                self.job["adapter_repo"],
                "model",
                stage,
                f"{label}/{d.name}",
                f"stall GRPO {label} {d.name}",
                label=label,
                step=_checkpoint_step(d),
                base_model=BASE_MODEL,
                warm_start=self.job["warm_start"],
            )
        except PushError as e:
            self.done[d.name] = {"error": str(e)}
        (OUT / "exports.json").write_text(json.dumps(self.done, indent=2, sort_keys=True) + "\n")

    @property
    def exported_steps(self) -> set[int]:
        return {int(name.rsplit("-", 1)[1]) for name, e in self.done.items() if "revision" in e}

    @property
    def failures(self) -> list[str]:
        return [f"{name}: {e['error']}" for name, e in sorted(self.done.items()) if "error" in e]


def write_steps(rows: list[dict], job: dict, gpu: GpuSampler) -> list[dict]:
    table = step_table(rows, job["usd_per_hour"], gpu.samples)
    peak = 0.0
    with (OUT / "steps.jsonl").open("w") as f:
        for entry in table:
            peak = max(peak, entry.get("smi_peak_frac") or 0.0, entry.get("cuda_peak_frac") or 0.0)
            f.write(json.dumps({**entry, "peak_mem_frac_so_far": round(peak, 4)}) + "\n")
    return table


class Monitor(threading.Thread):
    """Every MONITOR_POLL_S: export finished checkpoints, rewrite steps.jsonl, and stop the trainer (SIGTERM to its
    process group, SIGKILL KILL_GRACE_S later) at the deadline, when the server job has ended, or on a
    wallfacer.watch kill rule (job["watch"]; the checkpoint of the eval that fired it gets WATCH_SAVE_WAIT_S)."""

    def __init__(self, proc: subprocess.Popen, exporter: Exporter, gpu: GpuSampler, job: dict, gone) -> None:  # noqa: ANN001
        super().__init__(daemon=True)
        self.proc, self.exporter, self.gpu, self.job, self.gone = proc, exporter, gpu, job, gone
        self.halt = threading.Event()
        self.kind: str | None = None  # deadline | server | watch
        self.reason: str | None = None
        self.pending: tuple[str, float, int | None] | None = None  # a fired kill rule: reason, when, step to save
        self.signalled_at: float | None = None
        self.evals_seen = 0
        self.tasks_warned = False
        self.tasks_peak: dict = {"threads": 0, "frac": None, "pids_peak": None}

    def census(self, rows: list[dict]) -> None:
        """Record the container's task use each tick to OUT/tasks.jsonl; log it at every new dev eval and when it
        first nears its limit."""
        c = record_census()
        frac = tasks_frac(c)
        peak = self.tasks_peak
        peak["threads"] = max(peak["threads"], c["threads"])
        peak["frac"] = frac if peak["frac"] is None or (frac is not None and frac > peak["frac"]) else peak["frac"]
        peak["pids_peak"] = c["pids_peak"]
        evals = len(eval_rows(rows))
        near = frac is not None and frac >= TASKS_WARN_FRAC and not self.tasks_warned
        if evals > self.evals_seen or near:
            log(("NEAR THE TASK LIMIT: " if near else f"eval {evals}: ") + census_line(c))
        self.evals_seen, self.tasks_warned = evals, self.tasks_warned or near

    def run(self) -> None:
        while not self.halt.wait(MONITOR_POLL_S):
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 - the trainer keeps going; the next tick retries
                log(f"monitor: {type(e).__name__}: {e}")

    def tick(self) -> None:
        self.exporter.poll()
        rows = read_metrics(OUT / "metrics.jsonl")
        write_steps(rows, self.job, self.gpu)
        try:
            self.census(rows)
        except OSError as e:
            log(f"task census: {type(e).__name__}: {e}")
        now = time.monotonic()
        if self.signalled_at is not None:
            if self.proc.poll() is None and now - self.signalled_at > KILL_GRACE_S:
                log("trainer still up after SIGTERM: SIGKILL")
                os.killpg(self.proc.pid, signal.SIGKILL)
            return
        if now - T_START > deadline_s():
            self.stop("deadline", f"stopped at the {deadline_s():.0f} s deadline")
        elif reason := self.gone():
            self.stop("server", reason)
        elif self.pending:
            reason, since, step = self.pending
            saved = step is None or (self.exporter.ckpt_dir / f"checkpoint-{step}" / "trainer_state.json").is_file()
            if saved or now - since > WATCH_SAVE_WAIT_S:
                self.exporter.poll(final=True)
                self.stop("watch", reason)
        elif self.job["watch"]:
            from wallfacer.watch import check  # noqa: PLC0415 - from the shipped code, on PYTHONPATH

            if reasons := check(rows, C1_KEY, self.job["min_group_std"]):
                # the dev-gain rule fires on an eval row, logged before HF saves that step's checkpoint: keep it
                last_eval = max(eval_rows(rows), default=0)
                keep = any(r.startswith("no improvement") for r in reasons) and last_eval > 0
                step = last_eval if keep and last_eval % self.job["save_steps"] == 0 else None
                self.pending = ("; ".join(reasons), now, step)
                log(
                    f"kill rule fired ({self.pending[0]}); stopping after checkpoint-{step} is saved"
                    if step
                    else f"kill rule fired ({self.pending[0]}); stopping"
                )

    def stop(self, kind: str, reason: str) -> None:
        self.kind, self.reason, self.signalled_at = kind, reason, time.monotonic()
        log(f"STOP ({kind}): {reason}")
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)


def prepare_episodes(inputs: Path) -> None:
    """The shipped train/dev files (the launcher checked them against SHA256SUMS and their split fields) through
    prepare_data.py with the stall mix: train rows only for training, dev for the in-run evals."""
    src = Path("/wfdata/src")
    src.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "dev.jsonl"):
        shutil.copyfile(inputs / "data" / name, src / name)
    cmd = [
        sys.executable, "wallfacer/launch/prepare_data.py", "--src", str(src), "--out", "/wfdata/wallfacer-env",
        "--train-rows", str(inputs / "mix.json"),
    ]  # fmt: skip
    subprocess.run(cmd, cwd=WORKSPACE, check=True)


def grpo_train(inputs: Path, job: dict) -> None:  # noqa: PLR0915 - one linear run
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    subprocess.run(["tar", "-x", "-C", str(WORKSPACE), "-f", str(inputs / "code.tar")], check=True)
    install_tilelang()
    free_gb = shutil.disk_usage("/").free / 1e9
    log(f"disk: {free_gb:.0f} GB free, {job['disk_min_gb']} GB needed")
    if free_gb < job["disk_min_gb"]:
        raise RuntimeError(f"{free_gb:.0f} GB free on /, {job['disk_min_gb']} GB needed")
    prepare_episodes(inputs)
    stop_at, gone = deadline_s(), server_job_gone()
    host = f"{os.environ.get('HF_NETWORK_GROUP_PREFIX', '')}vllm"
    ip = resolve_ipv4(host, gone, stop_at)
    own = route_source_ipv4(ip)
    base = f"http://{ip}:{PORT}"
    log(f"server {host} = {ip}; this job advertises {own} for the weight sync; waiting for {base}/health")
    wait_healthy(base, gone, stop_at)
    log("start " + census_line(record_census()))
    ckpt = Path("/wf/ckpt") / job["label"]
    cmd = [
        "torchrun", "--nproc_per_node=1", "wallfacer/train.py", job["config"], f"--rollout_server_url={base}",
        f"--output_dir={ckpt}",
    ]  # fmt: skip
    env = {
        **os.environ,
        "VLLM_GROUP_HOST": own,
        "WF_INIT_ADAPTER": str(inputs / "adapter"),
        "WF_METRICS_JSONL": str(OUT / "metrics.jsonl"),
    }
    gpu, exporter = GpuSampler(OUT / "gpu-mem.csv"), Exporter(HfApi(), job, ckpt)
    gpu.start()
    t0 = time.monotonic()
    log(f"{' '.join(cmd)}; stopped at {stop_at:.0f} s")
    with (OUT / "train.log").open("w") as tlog:
        proc = subprocess.Popen(
            cmd,
            cwd=WORKSPACE,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        monitor = Monitor(proc, exporter, gpu, job, gone)
        monitor.start()
        for line in proc.stdout:
            print(line, end="", flush=True)  # noqa: T201 - the job log
            tlog.write(line)
        code = proc.wait()
    monitor.halt.set()
    monitor.join()
    gpu.stop()
    wall_s = time.monotonic() - t0
    exporter.poll(final=True)
    rows = read_metrics(OUT / "metrics.jsonl")
    write_steps(rows, job, gpu)
    if (ckpt / "completions").is_dir():
        shutil.copytree(ckpt / "completions", OUT / "completions", dirs_exist_ok=True)
    summary = {
        "train_wall_s": round(wall_s, 1),
        "exit_code": code,
        "stop": {"kind": monitor.kind, "reason": monitor.reason},
        "smi_peak_frac": gpu.peak,
        "exported": sorted(exporter.exported_steps),
        "server": base,
        "tasks_peak": monitor.tasks_peak,
        "failure_signs": failure_signs(OUT / "train.log"),
    }
    if job["stage"] == "smoke":
        result = gate_g2(rows, job["usd_per_hour"], gpu.peak)
        (OUT / "g2.json").write_text(json.dumps(result, indent=2) + "\n")
        summary["g2_pass"] = result["pass"]
    else:
        result = select_checkpoint(rows, exporter.exported_steps, job["nh_margin"])
        (OUT / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
        summary["selected"] = result["selected"]
    (OUT / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(json.dumps(summary))
    failed = list(exporter.failures)
    if monitor.kind in ("deadline", "server"):
        failed.append(monitor.reason)
    elif code != 0 and monitor.kind != "watch":
        signs = ", ".join(f"{name} x{n}" for name, n in summary["failure_signs"].items())
        failed.append(f"train.py exited {code}" + (f" ({signs})" if signs else ""))
    if not exporter.exported_steps:
        failed.append("no checkpoint exported")
    if monitor.kind == "watch":
        (OUT / "STOPPED").write_text(f"{monitor.reason}\n")
    if failed:
        (OUT / "FAILED").write_text("; ".join(failed))


ROLES = {
    "sample": sample,
    "train": train,
    "serve": serve,
    "eval-client": eval_client,
    "rollout-serve": rollout_serve,
    "grpo-train": grpo_train,
}


def main() -> None:
    role = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        inputs = fetch_inputs()
        job = json.loads((inputs / "job.json").read_text())
        ROLES[role](inputs, job)
    except BaseException as e:
        (OUT / "FAILED").write_text(f"{type(e).__name__}: {e}")
        raise
    finally:
        try:
            upload_outputs(role)  # serve only gets here when its setup failed: vllm serve replaces the process
        finally:
            if role in ("eval-client", "grpo-train"):
                cancel_server()
    if (OUT / "FAILED").exists():
        raise SystemExit(f"{role} failed: {(OUT / 'FAILED').read_text()}")


if __name__ == "__main__":
    main()
