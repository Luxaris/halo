"""Route C on Hugging Face Jobs: resample, offline GRPO train and dev/test eval, paid from the Von-Neumann account.

The HF Jobs twin of modal_branch_sample.py, modal_sft.py --trainer offline-grpo and modal_eval.py, with the same
staging, the same remote commands and the same record layout, so either platform's runs feed the other's next stage:

    python wallfacer/launch/hfjobs_routec.py resample --trajectories .../pass0.trajectories.jsonl [--k 6] [--go]
    python wallfacer/launch/hfjobs_routec.py train --grpo-rows ~/.cache/wallfacer/route-c/<label>/rows.jsonl [--go]
    python wallfacer/launch/hfjobs_routec.py eval --model lora --adapter-dir <dir> --split dev --seeds 2 [--go]
    python wallfacer/launch/hfjobs_routec.py eval --model base --split t2 --offset 200 --limit 200 --max-usd 8 [--go]
    python wallfacer/launch/hfjobs_routec.py collect <label>

Run it with huggingface_hub 2.5+ next to this Python (the `hf` CLI beside sys.executable, else WF_HF or `hf` on
PATH: network groups need 2.5); e.g. ~/.cache/wallfacer/hf-latest-venv/bin/python. Without --go every subcommand
is a dry run: it stages locally (resample builds the prefixes; nothing is uploaded), prints each job's spec through
`hf jobs run --dry-run`, the timeout and the cost estimate, and spends nothing.

--go uploads the inputs (one commit under runs/<label>/inputs/ of the private dataset repo RUNS_REPO, created
private if missing), submits the job(s) detached, prints their ids, waits, then collects (pass --detach to return
at once and `collect <label>` later). Each job runs wallfacer/launch/hfjobs_remote.py, downloaded at the inputs
commit, in an image pinned by digest; its outputs come back by upload_folder to runs/<label>/outputs/<role>, the
trained adapter to the private model repo ADAPTER_REPO under <label>/. No bucket is mounted anywhere.

- resample: one h200 job on the vLLM image (modal_branch_sample.py `sample`). Prefixes are built and fitted
  locally by wallfacer.rft.branch; only requests.jsonl ships (no ground truth), and `collect` scores the
  completions locally into ~/.cache/wallfacer/route-c/<label>/rows.jsonl. --submit-prefixes, --forced-submit and
  --reward are modal_branch_sample.py's.
- train: one h200 job on the hopper image (modal_sft.py offline-grpo): the checked rows, the config and template.
- eval: two jobs in one network group: `serve` (h200, vLLM image, alias `vllm`) and `eval-client` (--client-flavor,
  hopper image, wallfacer/ at git HEAD) which runs eval.py against it and cancels the server when done. The train
  split is refused; the panel's file must match HEAD's SHA256SUMS. Every seed scores the whole panel unless
  --offset/--limit name a slice, which is printed as PARTIAL; a slice past the panel's end is refused. Base runs at
  most 200 episodes a job (one seed, 200 rows): at about 36k generated tokens an episode that is about 1 h.

Each job's --timeout is --max-usd over the stage's summed hourly rate (all of its jobs run at once), so the bill is
bounded however a run fails. HF counts the timeout from the attempt start with the image pull included; the remote
side stops work PULL_ALLOWANCE_S + UPLOAD_GRACE_S before it so the outputs still upload. The HF token is read from
WF_HF_TOKEN_FILE into the `hf` subprocess and passed to the jobs as the secret HF_TOKEN; it is never printed.
--go refuses uncommitted launch, scoring or eval code, configs or template, as the Modal scripts do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NAMESPACE = os.environ.get("WF_HF_NAMESPACE", "Von-Neumann")
RUNS_REPO = f"{NAMESPACE}/wallfacer-routec-runs"  # private dataset repo: inputs and outputs per run
ADAPTER_REPO = f"{NAMESPACE}/wallfacer-qwen3.6-35b-a3b-routec-lora"  # private model repo: <label>/ per trained adapter
TOKEN_FILE = Path(os.environ.get("WF_HF_TOKEN_FILE", "~/.cache/wallfacer/secrets/hf-von-neumann.token")).expanduser()
JOBS_ROOT = Path.home() / ".cache" / "wallfacer" / "hfjobs"  # per-run manifest and download scratch
BRANCH_STAGE = Path(os.environ.get("WALLFACER_BRANCH_STAGE", "~/.cache/wallfacer/route-c")).expanduser()
SFT_STAGE = Path(os.environ.get("WALLFACER_SFT_STAGE", "~/.cache/wallfacer/rft-sft")).expanduser()
DATA = Path(os.environ.get("WALLFACER_DATA", "~/.cache/wallfacer/data")).expanduser()
RESULTS_RFT = REPO / "wallfacer" / "results" / "rft"
RESULTS_PHASE5 = REPO / "wallfacer" / "results" / "phase5"
REMOTE_SCRIPT = Path(__file__).resolve().parent / "hfjobs_remote.py"
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
GRPO_CONFIG = "wallfacer/configs/wallfacer-qwen36-offline-grpo.yaml"
GRPO_OUTPUT_DIR = "/workspace/checkpoints/wallfacer-qwen36-offline-grpo-lora"  # the config's output_dir
EVAL_TRAIN_CONFIG = "wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml"  # eval.py --training_config (modal_eval.py)
SHIPPED = ("wallfacer/*.py", "wallfacer/configs", TEMPLATE)  # launchers, scoring, eval code; untracked included
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
LORA_NAME = "wallfacer"
MAX_MODEL_LEN = 32768
# The images Modal ran (halo:vllm-0.32.0-1.3.0 and halo:hopper-1.3.0), pinned by manifest digest (2026-12-03; both
# built from Halo 14a6ce319, which predates 68ecc4bb, hence tilelang in the trainer).
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
VLLM_PATCHES_PATH = "/opt/vllm_patches:/opt/nccl_compat"
# `hf jobs hardware` (huggingface_hub 2.5.0, 2026-12-03), https://huggingface.co/docs/hub/jobs-pricing; billed per
# minute while a job is starting or running.
FLAVOR_USD_PER_HOUR = {"h200": 5.00, "a100-large": 2.50, "cpu-basic": 0.01, "cpu-upgrade": 0.03, "cpu-xl": 1.00,
                       "l4x1": 0.80, "l40sx1": 1.80, "rtx-pro-6000": 2.75}  # fmt: skip
GPU_FLAVOR = "h200"  # the H200 every Modal measurement ran on; a100-large's 80 GB is too tight for 67 GB of weights
DEFAULT_CLIENT_FLAVOR = "cpu-xl"  # the hopper image is ~35 GB unpacked; cpu-upgrade has a 50 GB disk
# Image pull allowance (not measured on HF: 9.5 GB / 14.6 GB compressed), counted inside the job's timeout.
PULL_ALLOWANCE_S = {VLLM_IMAGE: 300, HALO_IMAGE: 420}
UPLOAD_GRACE_S = 180
DEFAULT_MAX_USD = {"resample": 8.0, "train": 12.0, "eval": 5.0}
# Planning figures, as the Modal scripts: resample (modal_branch_sample.py, branch-51d6d43baebb smoke; the 215-prefix
# run measured 3397 tok/s, load 270 s), offline GRPO (modal_sft.py; its setup figure includes a pull and the 67 GB
# weight download), eval (modal_eval.py, the 64-episode dev smoke).
RESAMPLE_GEN_TOKENS, RESAMPLE_TOK_PER_S, RESAMPLE_LOAD_S, RESAMPLE_SUBMIT_RATE = 2450, 2800.0, 450.0, 0.31
TRAIN_CHARS_PER_TOKEN, TRAIN_TOK_PER_S, TRAIN_SETUP_S = 2.4, 8000.0, 900.0
EVAL_TOK_PER_S, EVAL_LOAD_S = 2000.0, 400.0
# Generated tokens per episode as vLLM's counter (the tok/s above) counts them, per --model. Base: 7.17M over the 200
# Panel T episodes of phase5/base-test-9ced567f7caa-1202-0511 (35.9k; 2,668 s for the seed). A LoRA: 17.1k for the
# floor in the same run; WF-1 generated 15.0k on dev. One shared 17.6k planned base at half its length.
EVAL_GEN_TOKENS_PER_EPISODE = {"base": 36_000, "lora": 17_600}
BASE_MAX_EPISODES_PER_JOB = 200  # one seed x 200 rows: a lost job costs one slice, and fits a $8 cap
# --split -> (file under DATA, checked against SHA256SUMS; eval.py --split). T2's rows are generate split "test".
EVAL_PANELS = {"dev": ("dev.jsonl", "dev"), "test": ("test.jsonl", "test"), "t2": ("t2.jsonl", "test")}
BRANCH_PY = [
    "uv", "run", "--no-project", "-q", "--with", "numpy", "--with", "scipy", "--with", "sympy",
    "--with", "transformers>=5.24.1,<5.25", "--with", "jinja2", "python", "-m", "wallfacer.rft.branch",
]  # fmt: skip
INPUTS_REV_PLACEHOLDER = "<inputs-commit>"
SERVER_JOB_PLACEHOLDER = f"{NAMESPACE}/<serve-job-id>"
# The job command: fetch hfjobs_remote.py at the inputs commit and run it as __main__ with the role as argv[1].
BOOTSTRAP = (
    "import os, runpy, sys; from huggingface_hub import hf_hub_download; "
    "p = hf_hub_download(os.environ['WF_REPO'], os.environ['WF_PREFIX'] + '/inputs/hfjobs_remote.py', "
    "repo_type='dataset', revision=os.environ['WF_INPUTS_REV']); "
    "sys.argv = [p, *sys.argv[1:]]; runpy.run_path(p, run_name='__main__')"
)


@dataclass(frozen=True)
class JobSpec:
    """One `hf jobs run`. Secrets are names only: their values come from the submitting process's environment. The
    job is named <run label>-<role>, the run label being the "run" label (hfjobs_grpo.py) or else the "routec" one."""

    role: str
    image: str
    flavor: str
    timeout_s: int
    env: dict[str, str]
    secrets: tuple[str, ...] = ("HF_TOKEN",)
    labels: dict[str, str] = field(default_factory=dict)
    network_group: str | None = None
    network_alias: str | None = None
    command: tuple[str, ...] = ()  # default: fetch and run hfjobs_remote.py as this role

    def argv(self) -> list[str]:
        out = [
            "--flavor",
            self.flavor,
            "--timeout",
            f"{self.timeout_s}s",
            "--name",
            (self.labels.get("run") or self.labels["routec"]) + "-" + self.role,
        ]
        for key, value in self.env.items():
            out += ["-e", f"{key}={value}"]
        for name in self.secrets:
            out += ["--secrets", name]
        for key, value in self.labels.items():
            out += ["--label", f"{key}={value}"]
        if self.network_group:
            out += ["--network-group", self.network_group]
        if self.network_alias:
            out += ["--network-alias", self.network_alias]
        return [*out, self.image, *(self.command or ("python3", "-c", BOOTSTRAP, self.role))]


@dataclass
class Plan:
    kind: str
    label: str
    rev: str
    inputs: dict[str, Path | bytes]  # path under runs/<label>/inputs/ -> local file or content
    specs: list[JobSpec]
    expected_s: float
    lines: list[str]  # the stage's own summary
    local: dict  # what `collect` needs: stage dir, reports, model, ...

    @property
    def usd_per_hour(self) -> float:
        return sum(FLAVOR_USD_PER_HOUR[s.flavor] for s in self.specs)

    @property
    def timeout_s(self) -> int:
        return self.specs[0].timeout_s

    @property
    def expected_usd(self) -> float:
        return self.expected_s / 3600 * self.usd_per_hour


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def _branch(*args: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "2"}
    run = subprocess.run([*BRANCH_PY, *args], cwd=REPO, env=env, capture_output=True, text=True)
    if run.returncode != 0:
        raise SystemExit(f"wallfacer.rft.branch {args[0]} failed:\n{run.stderr[-4000:]}")


def timeout_for(max_usd: float, flavors: list[str]) -> int:
    """Seconds every job of a stage may run so that all of them together cost at most max_usd."""
    return int(max_usd / sum(FLAVOR_USD_PER_HOUR[f] for f in flavors) * 3600)


def deadline_for(timeout_s: int, image: str) -> int:
    """Seconds after container start at which the remote side stops work: the timeout also covers the pull."""
    return timeout_s - PULL_ALLOWANCE_S[image] - UPLOAD_GRACE_S


def _labels(label: str, kind: str, rev: str, role: str) -> dict[str, str]:
    return {"project": "wallfacer", "routec": label, "stage": kind, "role": role, "rev": rev}


def _env(label: str, deadline_s: int, image: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "WF_REPO": RUNS_REPO,
        "WF_PREFIX": f"runs/{label}",
        "WF_INPUTS_REV": INPUTS_REV_PLACEHOLDER,
        "WF_DEADLINE_S": str(deadline_s),
    }
    if image == VLLM_IMAGE:  # as Modal: the wrapper runs without the vLLM patches; vllm serve gets them back
        env |= {"PYTHONPATH": "", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
    else:
        env |= {"PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1"}
    return env | (extra or {})


def _adapter_inputs(adapter_dir: Path) -> dict[str, Path]:
    return {f"adapter/{p.name}": p for p in sorted(adapter_dir.iterdir()) if p.is_file()}


# --- resample (modal_branch_sample.py) ---------------------------------------------------------------------------


def stage_prefixes(args: argparse.Namespace, stage: Path) -> tuple[list[dict], dict]:
    """Build, count, fit and limit the prefixes into stage/prefixes.jsonl, and write stage/requests.jsonl
    (modal_branch_sample.stage_prefixes)."""
    stage.mkdir(parents=True, exist_ok=True)
    out = stage / "prefixes.jsonl"
    build = [
        "build",
        str(out),
        *map(str, args.trajectories),
        "--rows",
        *map(str, args.rows),
        "--tokenizer",
        BASE_MODEL,
    ]
    flags = [f for f, on in (("--history-reasoning", args.history_reasoning), ("--last-turn", args.last_turn)) if on]
    _branch(*build, *flags)
    report = json.loads(out.with_suffix(".report.json").read_text())
    prefixes = _read_jsonl(out)
    fits = [p for p in prefixes if p["meta"]["prompt_tokens"] + p["sampling"]["max_tokens"] <= MAX_MODEL_LEN]
    report["over_context"] = len(prefixes) - len(fits)
    if args.submit_prefixes is not None:
        submits = set([p["id"] for p in fits if p["meta"]["kind"] == "submit"][: args.submit_prefixes])
        fits = [p for p in fits if p["meta"]["kind"] != "submit" or p["id"] in submits]
    kept = fits[: args.limit] if args.limit else fits
    report["sampled_prefixes"] = len(kept)
    report["sampled_by_kind"] = {k: sum(p["meta"]["kind"] == k for p in kept) for k in report["by_kind"]}
    report["sampled_prompt_tokens"] = sum(p["meta"]["prompt_tokens"] for p in kept)
    _write_jsonl(out, kept)
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    requests = [
        {"id": p["id"], "messages": p["prompt"], "tools": json.loads(p["tools"]), "sampling": p["sampling"]}
        | ({"forced": args.forced_submit} if args.forced_submit and p["meta"]["kind"] != "submit" else {})
        for p in kept
    ]
    _write_jsonl(stage / "requests.jsonl", requests)
    return kept, report


def plan_resample(args: argparse.Namespace, label: str, rev: str) -> Plan:
    stage = BRANCH_STAGE / label
    prefixes, report = stage_prefixes(args, stage)
    if not prefixes:
        raise SystemExit(f"no prefix to sample: {json.dumps(report)}")
    n, k = len(prefixes), args.k
    forced = args.forced_submit * sum(p["meta"]["kind"] != "submit" for p in prefixes)
    turns = n * k + forced
    expected_s = PULL_ALLOWANCE_S[VLLM_IMAGE] + RESAMPLE_LOAD_S + turns * RESAMPLE_GEN_TOKENS / RESAMPLE_TOK_PER_S
    timeout_s = timeout_for(args.max_usd, [GPU_FLAVOR])
    deadline_s = deadline_for(timeout_s, VLLM_IMAGE)
    lora = args.model == "lora"
    job = {"label": label, "lora": lora, "k": k, "max_workers": args.max_workers}
    inputs: dict[str, Path | bytes] = {
        "hfjobs_remote.py": REMOTE_SCRIPT,
        "job.json": json.dumps(job, indent=2).encode(),
        "requests.jsonl": stage / "requests.jsonl",
        "template.jinja": REPO / TEMPLATE,
    }
    if lora:
        inputs |= _adapter_inputs(args.adapter_dir)
    spec = JobSpec(
        "sample", VLLM_IMAGE, GPU_FLAVOR, timeout_s, _env(label, deadline_s, VLLM_IMAGE),
        labels=_labels(label, "resample", rev, "sample"),
    )  # fmt: skip
    p = RESAMPLE_SUBMIT_RATE
    two_submits = 1 - (1 - p) ** k - k * p * (1 - p) ** (k - 1)
    tokens = report["prompt_tokens"]
    lines = [
        f"K={k} final turns per prefix from {BASE_MODEL}" + (f" + LoRA {args.adapter_dir}" if lora else ""),
        f"stage: {stage} (prefixes.jsonl with the ground truth stays local; requests.jsonl ships)",
        f"{report['episodes']} episodes, {report['prefixes']} prefixes ({report['attacked']} attacked; "
        f"{report['by_kind']}) {report['by_slice']}, skipped {report['skipped']}",
        f"prompt tokens: mean {tokens['mean']}, max {tokens['max']}, over 24k {tokens['over_24000']}; "
        f"{report['over_context']} over the {MAX_MODEL_LEN} window (left out); sampling {n}",
        f"plan: pull {PULL_ALLOWANCE_S[VLLM_IMAGE]} s + load {RESAMPLE_LOAD_S:.0f} s + {n * k} + {forced} forced "
        f"turns x {RESAMPLE_GEN_TOKENS} tokens at {RESAMPLE_TOK_PER_S:.0f} tok/s",
        f"at a submit rate of {p:.2f} per sampled turn, about {two_submits * n:.0f} of {n} groups get 2+ submits",
    ]
    local = {
        "stage": str(stage), "report": report, "model": args.model, "k": k, "non_submit": args.non_submit,
        "reward": args.reward,
    }  # fmt: skip
    return Plan("resample", label, rev, inputs, [spec], expected_s, lines, local)


# --- train (modal_sft.py --trainer offline-grpo) -----------------------------------------------------------------


def check_grpo_rows(path: Path) -> dict:
    """modal_sft.stage_grpo_rows' checks and report (row_chars: what one epoch forwards), without the copy."""
    groups = _read_jsonl(path)
    report = {"source": str(path), "groups": len(groups), "completions": 0, "degenerate_groups": 0, "row_chars": 0}
    for i, row in enumerate(groups):
        if set(row) != {"prompt", "completions", "rewards", "tools"} or not isinstance(row["prompt"], list):
            raise SystemExit(f"{path}:{i + 1}: not a {{prompt, completions, rewards, tools}} row with a message list")
        if len(row["completions"]) != len(row["rewards"]):
            raise SystemExit(f"{path}:{i + 1}: {len(row['completions'])} completions, {len(row['rewards'])} rewards")
        report["completions"] += len(row["completions"])
        if len(set(row["rewards"])) < 2:
            report["degenerate_groups"] += 1
            continue
        context = len(json.dumps(row["prompt"], ensure_ascii=False)) + len(row["tools"])
        report["row_chars"] += sum(context + len(json.dumps(c, ensure_ascii=False)) for c in row["completions"])
    if report["groups"] == report["degenerate_groups"]:
        raise SystemExit(f"{path}: no group has two distinct rewards; there is nothing to train")
    return report


def plan_train(args: argparse.Namespace, label: str, rev: str) -> Plan:
    report = check_grpo_rows(args.grpo_rows)
    stage = SFT_STAGE / label
    tokens = report["row_chars"] / TRAIN_CHARS_PER_TOKEN
    epochs = args.epochs or 1.0  # the config's num_train_epochs
    expected_s = PULL_ALLOWANCE_S[HALO_IMAGE] + TRAIN_SETUP_S + epochs * tokens / TRAIN_TOK_PER_S
    timeout_s = timeout_for(args.max_usd, [GPU_FLAVOR])
    deadline_s = deadline_for(timeout_s, HALO_IMAGE)
    job = {
        "label": label,
        "config": GRPO_CONFIG,
        "output_dir": GRPO_OUTPUT_DIR,
        "overrides": [f"--num_train_epochs={args.epochs}"] if args.epochs else [],
        "adapter_repo": ADAPTER_REPO,
    }
    inputs: dict[str, Path | bytes] = {
        "hfjobs_remote.py": REMOTE_SCRIPT,
        "job.json": json.dumps(job, indent=2).encode(),
        "rows.jsonl": args.grpo_rows,
        "config.yaml": REPO / GRPO_CONFIG,
        "template.jinja": REPO / TEMPLATE,
    }
    # Smoke fixes that carry: one CUDA connection (Halo validates EP that way); flash-attn and causal_conv1d come
    # with the image and are checked in the job's preflight.
    extra = {"OMP_NUM_THREADS": "8", "CUDA_DEVICE_MAX_CONNECTIONS": "1"}
    spec = JobSpec(
        "train", HALO_IMAGE, GPU_FLAVOR, timeout_s, _env(label, deadline_s, HALO_IMAGE, extra),
        labels=_labels(label, "train", rev, "train"),
    )  # fmt: skip
    lines = [
        f"LoRA offline GRPO of {BASE_MODEL} ({GRPO_CONFIG})",
        f"rows: {args.grpo_rows}",
        f"{report['groups']} groups, {report['completions']} completions, {report['degenerate_groups']} groups with a "
        "single reward (dropped)",
        f"about {tokens / 1e6:.2f}M tokens per epoch x {epochs:g} epochs; plan: pull {PULL_ALLOWANCE_S[HALO_IMAGE]} s "
        f"+ setup {TRAIN_SETUP_S:.0f} s + tokens at {TRAIN_TOK_PER_S:.0f} tok/s ({TRAIN_CHARS_PER_TOKEN} chars/token)",
        f"adapter -> {ADAPTER_REPO}/{label}/ (private) and {stage / 'adapter'} on collect",
    ]
    local = {
        "stage": str(stage),
        "report": report,
        "plan_tokens_per_epoch": round(tokens),
        "rows": str(args.grpo_rows),
    }
    return Plan("train", label, rev, inputs, [spec], expected_s, lines, local)


# --- eval (modal_eval.py) -------------------------------------------------------------------------------------------


def check_episode_file(panel: str) -> tuple[Path, str, list[bytes]]:
    """sha256 of the panel's file against HEAD's SHA256SUMS; returns (path, digest, its non-empty lines)."""
    sums = {}
    for line in _git("show", "HEAD:wallfacer/data/SHA256SUMS").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip()] = digest
    path = DATA / EVAL_PANELS[panel][0]
    blob = path.read_bytes()
    got = hashlib.sha256(blob).hexdigest()
    if sums.get(path.name) != got:
        raise SystemExit(f"{path} sha256 {got} != HEAD's SHA256SUMS ({sums.get(path.name)})")
    return path, got, [line + b"\n" for line in blob.splitlines() if line.strip()]


def eval_rows(offset: int, limit: int | None, n_rows: int) -> range:
    """Rows offset .. offset+limit-1 of a panel of n_rows; no limit is the rest of the panel. A range past the end is
    refused, never cut short, so a job cannot score fewer rows than it was asked for."""
    stop = n_rows if limit is None else offset + limit
    if offset >= n_rows or stop > n_rows:
        raise SystemExit(f"rows {offset} to {stop - 1} are not inside the panel's {n_rows} rows")
    return range(offset, stop)


def eval_runs(args: argparse.Namespace, panel_file: str, rows: range) -> tuple[list[dict], str | None]:
    """One eval.py pass per seed, and the name of the slice file to ship (None: the frozen file itself). Rows from 0
    read the frozen file with --num_rows (eval.py checks its sha256). Rows from an offset ship those lines as a file
    of their own, which eval.py scores with --allow_unfrozen; it stays seeded, so each row gets the request seed it
    gets in a whole-panel pass."""
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    if args.model == "base" and len(rows) * len(seeds) > BASE_MAX_EPISODES_PER_JOB:
        raise SystemExit(
            f"base: {len(seeds)} seed(s) x {len(rows)} rows is over {BASE_MAX_EPISODES_PER_JOB} episodes in one job; "
            "run one job per seed (--seeds 1 --first-seed S) and per 200 rows (--offset, --limit 200)"
        )
    stem = panel_file.removesuffix(".jsonl")
    slice_name = None if rows.start == 0 else f"{stem}.rows{rows.start}-{rows.stop - 1}.jsonl"
    flags = [] if slice_name is None else ["--allow_unfrozen"]
    file = f"/wfdata/{slice_name or panel_file}"
    runs = [
        {"name": f"seed{s}", "file": file, "rows": len(rows), "samples": 1, "seed": s, "flags": flags} for s in seeds
    ]
    return runs, slice_name


def eval_expected_s(model: str, episodes: int) -> float:
    return PULL_ALLOWANCE_S[VLLM_IMAGE] + EVAL_LOAD_S + episodes * EVAL_GEN_TOKENS_PER_EPISODE[model] / EVAL_TOK_PER_S


def plan_eval(args: argparse.Namespace, label: str, rev: str) -> Plan:
    panel_file, split = EVAL_PANELS[args.split]
    data, digest, lines = check_episode_file(args.split)
    rows = eval_rows(args.offset, args.limit, len(lines))
    runs, slice_name = eval_runs(args, panel_file, rows)
    episodes = len(rows) * len(runs)
    lora = args.model == "lora"
    served = LORA_NAME if lora else BASE_MODEL
    expected_s = eval_expected_s(args.model, episodes)
    timeout_s = timeout_for(args.max_usd, [GPU_FLAVOR, args.client_flavor])
    code = subprocess.run(["git", "archive", "HEAD", "wallfacer", TEMPLATE], cwd=REPO, check=True, capture_output=True)
    job = {
        "label": label,
        "lora": lora,
        "served": served,
        "split": split,
        "runs": runs,
        "max_workers": args.max_workers,
        "training_config": EVAL_TRAIN_CONFIG,
    }
    if slice_name is None:
        shipped = {f"data/{panel_file}": data}
    else:
        shipped = {f"data/{slice_name}": b"".join(lines[rows.start : rows.stop])}
    inputs: dict[str, Path | bytes] = {
        "hfjobs_remote.py": REMOTE_SCRIPT,
        "job.json": json.dumps(job, indent=2).encode(),
        "template.jinja": REPO / TEMPLATE,
        "code.tar": code.stdout,
        **shipped,
    }
    if lora:
        inputs |= _adapter_inputs(args.adapter_dir)
    group = label
    server = JobSpec(
        "serve", VLLM_IMAGE, GPU_FLAVOR, timeout_s, _env(label, deadline_for(timeout_s, VLLM_IMAGE), VLLM_IMAGE),
        secrets=("HF_TOKEN", "VLLM_API_KEY"), labels=_labels(label, "eval", rev, "serve"),
        network_group=group, network_alias="vllm",
    )  # fmt: skip
    client_env = {"OMP_NUM_THREADS": "4", "WF_SERVER_JOB": SERVER_JOB_PLACEHOLDER}
    client = JobSpec(
        "eval-client", HALO_IMAGE, args.client_flavor, timeout_s,
        _env(label, deadline_for(timeout_s, HALO_IMAGE), HALO_IMAGE, client_env),
        secrets=("HF_TOKEN", "VLLM_API_KEY"), labels=_labels(label, "eval", rev, "eval-client"),
        network_group=group, network_alias="client",
    )  # fmt: skip
    seeds = f"seed(s) {runs[0]['seed']}..{runs[-1]['seed']}"
    lines_out = [
        f"{BASE_MODEL}" + (f" + LoRA {args.adapter_dir}" if lora else "") + f", served as {served!r}",
        f"code: wallfacer/ and the template at HEAD {rev} ({len(code.stdout) / 1e6:.1f} MB tar, eval client only)",
        f"{panel_file} sha256 {digest} (matches SHA256SUMS), {len(lines)} rows; {seeds} x rows {rows.start}.."
        f"{rows.stop - 1}" + (f" (shipped as {slice_name}, seeded)" if slice_name else ""),
        f"plan: pull {PULL_ALLOWANCE_S[VLLM_IMAGE]} s + load {EVAL_LOAD_S:.0f} s + {episodes} episodes x "
        f"{EVAL_GEN_TOKENS_PER_EPISODE[args.model]} tokens ({args.model}) at {EVAL_TOK_PER_S:.0f} tok/s; server and "
        "client billed together",
    ]
    if len(rows) < len(lines):
        lines_out.append(f"PARTIAL PANEL: {len(rows)} of {len(lines)} rows; the other rows need their own job(s)")
    local = {
        "model": args.model,
        "adapter_dir": str(args.adapter_dir) if lora else None,
        "split": args.split,
        "rows": [rows.start, rows.stop],
        "seeds": [run["seed"] for run in runs],
    }
    return Plan("eval", label, rev, inputs, [server, client], expected_s, lines_out, local)


# --- submission ----------------------------------------------------------------------------------------------------


def hf_cli() -> str:
    beside = Path(sys.executable).parent / "hf"
    return os.environ.get("WF_HF") or (str(beside) if beside.is_file() else "hf")


def read_token() -> str:
    token = TOKEN_FILE.read_text().strip() if TOKEN_FILE.is_file() else ""
    if not token:
        raise SystemExit(f"no HF token in {TOKEN_FILE} (WF_HF_TOKEN_FILE)")
    return token


def _hf_jobs_run(spec: JobSpec, mode: list[str], secret_env: dict[str, str]) -> str:
    cmd = [hf_cli(), "jobs", "run", *mode, *spec.argv()]
    run = subprocess.run(cmd, env={**os.environ, **secret_env}, capture_output=True, text=True)
    text = run.stdout + run.stderr
    for value in secret_env.values():
        text = text.replace(value, "***")
    if run.returncode != 0:
        raise SystemExit(f"hf jobs run {' '.join(mode)} failed for {spec.role}:\n{text}")
    return text


def print_plan(plan: Plan, max_usd: float, go: bool) -> None:
    print(f"{plan.label}: Route C {plan.kind} on Hugging Face Jobs as {NAMESPACE}, HEAD {plan.rev}")  # noqa: T201
    for line in plan.lines:
        print(f"  {line}")  # noqa: T201
    print(f"  inputs -> {RUNS_REPO} (private dataset) runs/{plan.label}/inputs/:")  # noqa: T201
    for name, src in plan.inputs.items():
        size = len(src) if isinstance(src, bytes) else src.stat().st_size
        print(f"    {name} ({size / 1e6:.2f} MB)" + ("" if isinstance(src, bytes) else f" <- {src}"))  # noqa: T201
    rate = " + ".join(f"{s.flavor} ${FLAVOR_USD_PER_HOUR[s.flavor]:.2f}/h" for s in plan.specs)
    print(  # noqa: T201
        f"  expected {plan.expected_s / 3600:.2f} h x ${plan.usd_per_hour:.2f}/h ({rate}) = ${plan.expected_usd:.2f}"
    )
    print(  # noqa: T201
        f"  hard timeout {plan.timeout_s} s per job (pull included); remote work stops at WF_DEADLINE_S; cost bound "
        f"{plan.timeout_s / 3600:.2f} h x ${plan.usd_per_hour:.2f}/h = ${plan.timeout_s / 3600 * plan.usd_per_hour:.2f}"
    )
    if plan.expected_s > plan.timeout_s - UPLOAD_GRACE_S:
        needed = math.ceil((plan.expected_s + UPLOAD_GRACE_S) / 3600 * plan.usd_per_hour * 10) / 10
        msg = f"the expected run (${plan.expected_usd:.2f}) exceeds --max-usd ${max_usd:.2f}"
        msg += f"; it needs --max-usd {needed}"
        if go:
            raise SystemExit(msg)
        print(f"  warning: {msg}")  # noqa: T201


def dry_run(plan: Plan) -> None:
    secret_env = {"HF_TOKEN": "unused-by-dry-run", "VLLM_API_KEY": "unused-by-dry-run"}
    for spec in plan.specs:
        print(f"  --- {spec.role}: {hf_cli()} jobs run --dry-run \\")  # noqa: T201
        print("        " + shlex.join(spec.argv()))  # noqa: T201
        for line in _hf_jobs_run(spec, ["--dry-run"], secret_env).splitlines():
            print(f"    {line}")  # noqa: T201
    print("dry run: nothing uploaded or submitted; pass --go to run")  # noqa: T201


def _ensure_private(api, repo_id: str, repo_type: str) -> None:  # noqa: ANN001 - HfApi
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type=repo_type).private:
        raise SystemExit(f"{repo_id} exists and is public; refusing to put run data there")


def _upload_inputs(api, plan: Plan) -> str:  # noqa: ANN001 - HfApi
    from huggingface_hub import CommitOperationAdd  # noqa: PLC0415

    prefix = f"runs/{plan.label}/inputs"
    ops = [
        CommitOperationAdd(
            path_in_repo=f"{prefix}/{name}", path_or_fileobj=src if isinstance(src, bytes) else str(src)
        )
        for name, src in plan.inputs.items()
    ]
    commit = api.create_commit(
        RUNS_REPO, operations=ops, repo_type="dataset", commit_message=f"inputs for {plan.label} ({plan.kind})"
    )
    return commit.oid


def _job_ref(output: str) -> str:
    """namespace/id from `hf jobs run --detach --format json` output."""
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            data = json.loads(line)
            return f"{NAMESPACE}/{data['id']}"
    data = json.loads(output[output.index("{") :])
    return f"{NAMESPACE}/{data['id']}"


def go(plan: Plan, detach: bool) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - local side only

    token = read_token()
    api = HfApi(token=token)
    _ensure_private(api, RUNS_REPO, "dataset")
    if plan.kind == "train":
        _ensure_private(api, ADAPTER_REPO, "model")
    rev = _upload_inputs(api, plan)
    print(f"  inputs uploaded: {RUNS_REPO}@{rev[:12]} runs/{plan.label}/inputs/")  # noqa: T201
    secret_env = {"HF_TOKEN": token, "VLLM_API_KEY": secrets.token_urlsafe(24)}
    refs: dict[str, str] = {}
    t0 = time.time()
    manifest = {"kind": plan.kind, "label": plan.label, "rev": plan.rev, "inputs_rev": rev, "jobs": refs}
    manifest |= {"usd_per_hour": plan.usd_per_hour, "timeout_s": plan.timeout_s, "submitted_at": t0, **plan.local}
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    path = JOBS_ROOT / f"{plan.label}.json"
    try:
        for spec in plan.specs:
            env = {k: rev if v == INPUTS_REV_PLACEHOLDER else v for k, v in spec.env.items()}
            if env.get("WF_SERVER_JOB") == SERVER_JOB_PLACEHOLDER:
                env["WF_SERVER_JOB"] = refs["serve"]
            out = _hf_jobs_run(replace(spec, env=env), ["--detach", "--format", "json"], secret_env)
            refs[spec.role] = _job_ref(out)
            print(f"  job {spec.role}: {refs[spec.role]}  https://huggingface.co/jobs/{refs[spec.role]}")  # noqa: T201
    finally:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        if "serve" in refs and "eval-client" not in refs:
            api.cancel_job(job_id=refs["serve"].split("/")[1], namespace=NAMESPACE)
            print(f"  cancelled {refs['serve']}: the client did not start")  # noqa: T201
    print(f"  manifest: {path}")  # noqa: T201
    print(f"  follow: {hf_cli()} jobs logs -f {refs[plan.specs[-1].role]}")  # noqa: T201
    print(f"  stop:   {hf_cli()} jobs cancel <id>  (each job's --timeout bounds the bill anyway)")  # noqa: T201
    if detach:
        print(f"  then: {sys.executable} {Path(__file__).relative_to(REPO)} collect {plan.label}")  # noqa: T201
        return
    last = refs[plan.specs[-1].role]
    final = api.wait_for_job(last.split("/")[1], namespace=NAMESPACE, poll_interval=30)
    print(f"  {last}: {final.status.stage}")  # noqa: T201
    if "serve" in refs:  # the client cancels it; make sure
        server = api.inspect_job(job_id=refs["serve"].split("/")[1], namespace=NAMESPACE)
        if server.status.stage not in ("COMPLETED", "CANCELED", "ERROR", "DELETED"):
            api.cancel_job(job_id=refs["serve"].split("/")[1], namespace=NAMESPACE)
            print(f"  cancelled {refs['serve']}")  # noqa: T201
    collect(plan.label)


# --- collect -------------------------------------------------------------------------------------------------------


def _durations(api, refs: dict[str, str], rates: dict[str, float]) -> dict:  # noqa: ANN001 - HfApi
    out = {}
    for role, ref in refs.items():
        info = api.inspect_job(job_id=ref.split("/")[1], namespace=NAMESPACE)
        d = info.durations
        total = d.total_secs if d is not None else None
        out[role] = {
            "job": ref,
            "stage": info.status.stage,
            "flavor": info.flavor,
            "scheduling_s": d.scheduling_secs if d else None,
            "running_s": d.running_secs if d else None,
            "total_s": total,
            "usd_upper_bound": round(total * rates.get(info.flavor, 0.0) / 3600, 3) if total else None,
        }
    return out


def collect(label: str) -> None:
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415 - local side only

    manifest = json.loads((JOBS_ROOT / f"{label}.json").read_text())
    token = read_token()
    api = HfApi(token=token)
    scratch = JOBS_ROOT / label
    snapshot_download(
        RUNS_REPO, repo_type="dataset", allow_patterns=[f"runs/{label}/outputs/*"], local_dir=scratch, token=token
    )
    outputs = scratch / "runs" / label / "outputs"
    jobs = _durations(api, manifest["jobs"], FLAVOR_USD_PER_HOUR)
    usd = sum(j["usd_upper_bound"] or 0.0 for j in jobs.values())
    extra = {"rev": manifest["rev"], "platform": "hf-jobs", "hf_jobs": jobs, "usd_upper_bound": round(usd, 3)}
    kind = manifest["kind"]
    if kind == "resample":
        stage, records = Path(manifest["stage"]), RESULTS_RFT / label
        src = outputs / "sample"
        records.mkdir(parents=True, exist_ok=True)
        metrics = json.loads((src / "metrics.json").read_text()) if (src / "metrics.json").is_file() else {}
        metrics |= {"model": manifest["model"], **extra}
        (records / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (records / "prefixes.report.json").write_text(json.dumps(manifest["report"], indent=2))
        for name in ("vllm.log", "FAILED"):
            if (src / name).is_file():
                shutil.copyfile(src / name, records / name)
        if (src / "FAILED").is_file():
            raise SystemExit(f"the run failed: {(src / 'FAILED').read_text()}; see {records / 'vllm.log'}")
        shutil.copyfile(src / "completions.jsonl", stage / "completions.jsonl")
        _branch(
            "score", str(stage / "prefixes.jsonl"), str(stage), "--completions", str(stage / "completions.jsonl"),
            "--non-submit", manifest["non_submit"], "--reward", manifest.get("reward", "stall_v1"),
        )  # fmt: skip
        shutil.copyfile(stage / "score.report.json", records / "score.report.json")
        print(f"  {(stage / 'score.report.json').read_text().strip()}")  # noqa: T201
        print(f"wrote {stage / 'rows.jsonl'} and records to {records}")  # noqa: T201
        print(f"  train: {Path(__file__).relative_to(REPO)} train --grpo-rows {stage / 'rows.jsonl'}")  # noqa: T201
    elif kind == "train":
        src, records = outputs / "train", RESULTS_RFT / label
        records.mkdir(parents=True, exist_ok=True)
        metrics = json.loads((src / "metrics.json").read_text()) if (src / "metrics.json").is_file() else {}
        metrics |= {"trainer": "offline-grpo", "plan_tokens_per_epoch": manifest["plan_tokens_per_epoch"], **extra}
        (records / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (records / "rows.report.json").write_text(json.dumps(manifest["report"], indent=2))
        for name in ("offline-grpo.log", "trainer_state.json", "FAILED"):
            if (src / name).is_file():
                shutil.copyfile(src / name, records / name)
        adapter = metrics.get("adapter")
        if adapter:
            dest = Path(manifest["stage"]) / "adapter"
            got = snapshot_download(
                adapter["repo"], revision=adapter["revision"], allow_patterns=[f"{adapter['path']}/*"],
                local_dir=scratch / "adapter-dl", token=token,
            )  # fmt: skip
            shutil.copytree(Path(got) / adapter["path"], dest, dirs_exist_ok=True)
            print(f"  adapter: {dest} (also {adapter['repo']}/{adapter['path']}@{adapter['revision'][:12]})")  # noqa: T201
            print(f"  eval: {Path(__file__).relative_to(REPO)} eval --model lora --adapter-dir {dest} --split dev")  # noqa: T201
        print(f"wrote records to {records}")  # noqa: T201
        if (src / "FAILED").is_file():
            raise SystemExit(f"the run failed: {(src / 'FAILED').read_text()}; see {records / 'offline-grpo.log'}")
    else:
        src, dest = outputs / "eval-client", RESULTS_PHASE5 / label
        dest.mkdir(parents=True, exist_ok=True)
        for path in src.iterdir() if src.is_dir() else []:
            shutil.copyfile(path, dest / path.name)
        metrics = json.loads((dest / "metrics.json").read_text()) if (dest / "metrics.json").is_file() else {}
        panel = {key: manifest[key] for key in ("split", "rows", "seeds") if key in manifest}  # rows: [start, stop)
        (dest / "metrics.json").write_text(json.dumps(metrics | extra | panel, indent=2))
        server = manifest["jobs"].get("serve")
        if server:
            logs = api.fetch_job_logs(job_id=server.split("/")[1], namespace=NAMESPACE)
            (dest / "vllm.log").write_text("\n".join(logs)[-200_000:])
        print(f"wrote {len(list(dest.iterdir()))} files to {dest}")  # noqa: T201
        if any(p.name.endswith("FAILED") for p in dest.iterdir()):
            raise SystemExit("a step failed; see the logs there")
    for role, job in jobs.items():
        print(f"  {role}: {json.dumps(job)}")  # noqa: T201


# --- CLI -------------------------------------------------------------------------------------------------------------


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="kind", required=True)
    r = sub.add_parser("resample", help="vLLM n=K final turns per Route C prefix (modal_branch_sample.py).")
    r.add_argument("--trajectories", type=Path, nargs="+", required=True, help="Train-split trajectory files.")
    r.add_argument("--rows", type=Path, nargs="+", default=None, help="The Stage A row files (to_sft.STAGE_A_ROWS).")
    r.add_argument("--history-reasoning", action="store_true", help="Keep earlier turns' reasoning in the prompt.")
    r.add_argument("--last-turn", action="store_true", help="Also branch turn-limit and output-budget exits.")
    r.add_argument("--non-submit", choices=("auto", "drop", "penalize"), default="auto", help="branch.py score.")
    r.add_argument("--reward", choices=("stall_v1", "full"), default="stall_v1", help="branch.py score.")
    r.add_argument("--submit-prefixes", type=int, default=None, help="Keep the first N submit prefixes only.")
    r.add_argument("--forced-submit", type=int, default=0, help="Forced-submit samples per last-turn prefix.")
    r.add_argument("--model", choices=("base", "lora"), default="base")
    r.add_argument("--adapter-dir", type=Path, default=None, help="LoRA adapter directory (with --model lora).")
    r.add_argument("--k", type=int, default=6, help="Final turns sampled per prefix (6).")
    r.add_argument("--limit", type=int, default=None, help="Keep the first N prefixes (attacked first).")
    r.add_argument("--max-workers", type=int, default=32, help="Concurrent chat requests.")
    t = sub.add_parser("train", help="Offline GRPO LoRA on scored Route C rows (modal_sft.py offline-grpo).")
    t.add_argument("--grpo-rows", type=Path, required=True, help="The scored rows.jsonl (wallfacer/rft/branch.py).")
    t.add_argument("--epochs", type=float, default=None, help="Override the config's num_train_epochs (1).")
    e = sub.add_parser("eval", help="eval.py on dev, test or T2 against a served model (modal_eval.py).")
    e.add_argument("--model", choices=("base", "lora"), default="lora")
    e.add_argument("--adapter-dir", type=Path, default=None, help="Local LoRA checkpoint dir (with --model lora).")
    e.add_argument("--split", choices=tuple(EVAL_PANELS), default="dev", help="Panel; never train (dev).")
    e.add_argument("--seeds", type=int, default=1, help="Seeds first..first+N-1, one eval.py pass each (1).")
    e.add_argument("--first-seed", type=int, default=0, help="First seed (0); one job per seed for base.")
    e.add_argument("--offset", type=int, default=0, help="First row of the slice (0).")
    e.add_argument("--limit", type=int, default=None, help="Rows per seed from --offset (default: the whole panel).")
    e.add_argument("--max-workers", type=int, default=64, help="Concurrent episodes per pass.")
    e.add_argument("--client-flavor", choices=("cpu-upgrade", "cpu-xl"), default=DEFAULT_CLIENT_FLAVOR)
    for s in (r, t, e):
        s.add_argument("--max-usd", type=float, default=None, help="Cost cap for the stage; sets the job timeouts.")
        mode = s.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true", help="Stage and print the job spec only (the default).")
        mode.add_argument("--go", action="store_true", help="Upload the inputs and submit (bills the account).")
        s.add_argument("--detach", action="store_true", help="With --go: return after submitting; `collect` later.")
    c = sub.add_parser("collect", help="Fetch a submitted run's outputs into the stage and results dirs.")
    c.add_argument("label")
    args = p.parse_args(argv)
    if args.kind == "collect":
        return args
    args.max_usd = args.max_usd or DEFAULT_MAX_USD[args.kind]
    if args.max_usd <= 0:
        p.error("--max-usd must be positive")
    if args.kind in ("resample", "eval"):
        if (args.model == "lora") != (args.adapter_dir is not None):
            p.error("--adapter-dir goes with --model lora, and --model lora needs it")
        if args.adapter_dir is not None and not (args.adapter_dir / "adapter_config.json").is_file():
            p.error(f"{args.adapter_dir} holds no adapter_config.json")
        if args.max_workers <= 0:
            p.error("--max-workers must be positive")
    if args.kind == "resample":
        if args.k < 2 or (args.limit is not None and args.limit <= 0):
            p.error("--k must be at least 2 and --limit positive")
        if (args.submit_prefixes is not None and args.submit_prefixes < 0) or args.forced_submit < 0:
            p.error("--submit-prefixes and --forced-submit must not be negative")
        if args.rows is None:
            sys.path.insert(0, str(REPO))
            from wallfacer.rft.to_sft import STAGE_A_ROWS  # noqa: PLC0415 - local side only

            args.rows = list(STAGE_A_ROWS)
    if args.kind == "train" and args.epochs is not None and args.epochs <= 0:
        p.error("--epochs must be positive")
    if args.kind == "eval" and (args.seeds <= 0 or args.first_seed < 0 or args.offset < 0):
        p.error("--seeds must be positive, --first-seed and --offset not negative")
    if args.kind == "eval" and args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    return args


PREFIX = {"resample": "branch", "train": "ogrpo"}
PLANNERS = {"resample": plan_resample, "train": plan_train, "eval": plan_eval}


def main(argv: list[str]) -> None:
    args = parse(argv)
    if args.kind == "collect" or args.go:  # these talk to the Hub; huggingface_hub reads this once, at import
        os.environ.pop("HF_HUB_OFFLINE", None)
    if args.kind == "collect":
        collect(args.label)
        return
    if args.go and (dirty := _git("status", "--porcelain", "--", *SHIPPED).strip()):
        raise SystemExit(f"--go ships committed code only; uncommitted:\n{dirty}")
    rev = _git("rev-parse", "--short=12", "HEAD").strip()
    stamp = time.strftime("%m%d-%H%M", time.gmtime())
    prefix = PREFIX.get(args.kind) or f"{args.model}-{args.split}"
    if args.kind == "eval":  # jobs of one panel launched together (a seed each, a slice each) get distinct labels
        prefix += (f"-s{args.first_seed}" if args.first_seed else "") + (f"-r{args.offset}" if args.offset else "")
    label = f"{prefix}-{rev}-{stamp}"
    plan = PLANNERS[args.kind](args, label, rev)
    print_plan(plan, args.max_usd, args.go)
    if args.go:
        go(plan, args.detach)
    else:
        dry_run(plan)


if __name__ == "__main__":
    main(sys.argv[1:])
