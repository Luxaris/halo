"""RFT on Modal with Halo's trainers on 1 H200 in Halo's hopper image: Stage B LoRA SFT of Qwen3.6-35B-A3B on its own
kept Stage A turns (ENDGAME-PLAN.md section 8.6), or a Route C offline GRPO round on scored decision-turn groups
(GRPO-ROUTES.md section 3).

    MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_sft.py \
        --trajectories wallfacer/results/rft/stageA-<rev>-<time>/pass0.trajectories.jsonl [... pass1 ...] \
        [--rows ROWS.jsonl ...] [--epochs N] [--max-usd 7] [--go]
    ... wallfacer/launch/modal_sft.py --trainer offline-grpo --grpo-rows <modal_branch_sample.py run>/rows.jsonl \
        [--epochs N] [--lr LR] [--max-usd 20] [--go]
    ... wallfacer/launch/modal_sft.py --trainer offline-grpo-adv --grpo-rows <episode_rows.py build>/rows.jsonl ...

- Rows (sft, the default): the trajectory files are converted here with wallfacer/rft/to_sft.py (the 8.6 filter, one
  row per assistant turn) into $WALLFACER_SFT_STAGE/<run>/rows.jsonl (default ~/.cache/wallfacer/rft-sft). --rows
  names the Stage A row files they were rolled out on, whose `sophon` field is each episode's stratum (default:
  to_sft's stageA-decay.jsonl and stageA-collider.jsonl). Every file must be a train-split rollout of the base model
  (its meta line says so); a dev or test file is refused, so the dev smoke trajectories can never be trained on.
- Rows (offline-grpo): the `{prompt, completions, rewards, tools}` groups wallfacer/rft/branch.py scored from
  modal_branch_sample.py's completions (its prefixes come from train-split rollouts only), copied to the same stage
  dir. Groups with a single reward carry no gradient; the config drops them and the plan leaves them out.
- Rows (offline-grpo-adv): the same, plus per-turn rows that carry their own `advantages` and `group_size`
  (wallfacer/rft/episode_rows.py); the run is `torchrun wallfacer/rft/offline_grpo_adv.py <config>`, Halo's offline
  GRPO script with its row tokenizer patched at runtime to use those advantages (Halo itself unchanged). A row with
  null advantages is a plain group, a row whose given advantages are all 0 carries no gradient.
- Image: Halo's hopper image with the rows, both configs (wallfacer-qwen36-rft-sft.yaml,
  wallfacer-qwen36-offline-grpo.yaml) and the Qwen3.6 chat template added (add_local_file). No Modal Volume: the
  base weights download from the Hub inside the container (the repo is not gated) and the adapter comes back as
  bytes.
- Run, in /workspace, its log streamed to the Modal log: `python scripts/training/sft.py <config>` (single process),
  or `torchrun --nproc_per_node=1 scripts/training/grpo/offline.py <config>`.
- Output: the last checkpoint's adapter (adapter_config.json, adapter_model.safetensors and the tokenizer files) to
  $WALLFACER_SFT_STAGE/<run>/adapter/ (out of git: tens of MB), servable with `modal_eval.py --model lora
  --adapter-dir <that dir>`; the rows report, trainer_state.json, metrics.json and the log tail to
  wallfacer/results/rft/<run>/ (<run> is sft-<rev>-<time> or ogrpo-<rev>-<time>).
- Timeout: --max-usd / (H200 $4.99/h + 8 CPU x $0.047/h + 128 GiB x $0.008/h, the memory limit), so the run stays
  under the cap even at the limit; the trainer itself is stopped 3 minutes earlier so its log still comes back.
- Without --go (the default) it stages the rows, prints the plan, the expected time and $ and the cost bound;
  nothing runs on Modal. --go refuses uncommitted edits to wallfacer/rft, the configs or the template.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

# Inside a container this file is /root/modal_sft.py; REPO is used only on the local side.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
if modal.is_local():
    sys.path.insert(0, str(REPO))
STAGE_ROOT = Path(os.environ.get("WALLFACER_SFT_STAGE", "~/.cache/wallfacer/rft-sft")).expanduser()
RESULTS_RFT = REPO / "wallfacer" / "results" / "rft"
WORKSPACE = "/workspace"
# Per trainer: the config, the command run on it, the config's output_dir, its num_train_epochs and the run label.
TRAINERS = {
    "sft": {
        "config": "wallfacer/configs/wallfacer-qwen36-rft-sft.yaml",
        "command": ["python", "scripts/training/sft.py"],
        "output_dir": f"{WORKSPACE}/checkpoints/wallfacer-qwen36-rft-lora",
        "epochs": 2.0,
        "label": "sft",
    },
    "offline-grpo": {
        "config": "wallfacer/configs/wallfacer-qwen36-offline-grpo.yaml",
        "command": ["torchrun", "--nproc_per_node=1", "scripts/training/grpo/offline.py"],
        "output_dir": f"{WORKSPACE}/checkpoints/wallfacer-qwen36-offline-grpo-lora",
        "epochs": 1.0,
        "label": "ogrpo",
    },
    "offline-grpo-adv": {
        "config": "wallfacer/configs/wallfacer-qwen36-offline-grpo.yaml",
        "command": ["torchrun", "--nproc_per_node=1", "wallfacer/rft/offline_grpo_adv.py"],
        "output_dir": f"{WORKSPACE}/checkpoints/wallfacer-qwen36-offline-grpo-lora",
        "epochs": 1.0,
        "label": "wgrpo",
    },
}
GRPO_TRAINERS = ("offline-grpo", "offline-grpo-adv")
GRPO_KEYS = {"prompt", "completions", "rewards", "tools"}
GIVEN_KEYS = {"advantages", "group_size"}  # offline-grpo-adv rows (wallfacer/rft/offline_grpo_adv.py)
# The runtime patch and the package files that make it importable under PYTHONPATH=/workspace.
PATCH_FILES = (
    "wallfacer/__init__.py",
    "wallfacer/rft/__init__.py",
    "wallfacer/rft/offline_grpo_adv.py",
    "wallfacer/rft/sft_warm.py",
)
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
SHIPPED = ("wallfacer/rft", *PATCH_FILES, *(t["config"] for t in TRAINERS.values()), TEMPLATE)
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
REMOTE_ROWS = f"{WORKSPACE}/rft/rows.jsonl"  # both configs' dataset entry
REMOTE_INIT_ADAPTER = f"{WORKSPACE}/rft/init-adapter"  # --init-adapter (wallfacer/rft/offline_grpo_adv.py)
SFT_CPU, SFT_MEM_GIB, SFT_MEM_LIMIT_GIB = 8, 32, 128
GPU_USD_PER_HOUR = 4.99
USD_PER_HOUR = GPU_USD_PER_HOUR + SFT_CPU * 0.047 + SFT_MEM_LIMIT_GIB * 0.008
DEFAULT_MAX_USD = 7.0
LOG_GRACE_S = 180
# Planning figures, ENDGAME-PLAN.md 8.6 and the final report: characters of a row's `prompt` JSON per token (2.46 on
# the dev smoke rows under the Qwen3.6 tokenizer, rounded down so tokens are overestimated), H200 LoRA training
# tokens per second (Halo's B300 EP1 Qwen3.6 rate scaled to H200 bf16 peak, then down; the floor SFT run measured
# 12.7k packed), and the time to pull the image, download 67 GB of weights, load and warm the kernels.
PLAN_CHARS_PER_TOKEN, PLAN_TOK_PER_S, PLAN_SETUP_S = 2.4, 8000.0, 900.0
ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)


def _parse(argv: list[str]) -> argparse.Namespace:
    from wallfacer.rft.to_sft import STAGE_A_ROWS  # noqa: PLC0415 - local side only

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trainer", choices=sorted(TRAINERS), default="sft", help="Halo trainer and config (sft).")
    p.add_argument("--trajectories", type=Path, nargs="+", help="sft: Stage A pass<i>.trajectories.jsonl.")
    p.add_argument(
        "--sft-rows",
        type=Path,
        help="sft: ready Halo SFT turn rows (wallfacer/rft/kimi_sft.py build), instead of --trajectories.",
    )
    p.add_argument("--rows", type=Path, nargs="+", default=list(STAGE_A_ROWS), help="sft: the Stage A row files.")
    p.add_argument("--grpo-rows", type=Path, help="offline-grpo(-adv): the scored rows.jsonl.")
    p.add_argument("--epochs", type=float, default=None, help="Override the config's num_train_epochs.")
    p.add_argument("--lr", type=float, default=None, help="Override the config's learning_rate.")
    p.add_argument("--kl-beta", type=float, default=None, help="offline-grpo(-adv): override the config's kl_beta.")
    p.add_argument(
        "--init-adapter",
        type=Path,
        help="offline-grpo-adv: start the LoRA from this adapter dir's weights (same r, alpha and targets).",
    )
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="Cost cap; sets the hard timeout.")
    p.add_argument(
        "--warmup-ratio", type=float, default=None, help="Warmup share of the steps (replaces warmup_steps)."
    )
    p.add_argument(
        "--plan-tok-per-s",
        type=float,
        default=PLAN_TOK_PER_S,
        help="Planning training rate for the expected time (the floor SFT run measured about 19k attended tok/s).",
    )
    p.add_argument("--go", action="store_true", help="Run on Modal (default: dry run).")
    args = p.parse_args(argv)
    if args.max_usd <= 0 or (args.epochs is not None and args.epochs <= 0) or (args.lr is not None and args.lr <= 0):
        p.error("--max-usd, --epochs and --lr must be positive")
    if args.trainer == "sft" and (bool(args.trajectories) == bool(args.sft_rows) or args.grpo_rows):
        p.error("--trainer sft takes --trajectories or --sft-rows, not --grpo-rows")
    if args.sft_rows and args.trainer != "sft":
        p.error("--sft-rows is for --trainer sft")
    if args.trainer in GRPO_TRAINERS and (not args.grpo_rows or args.trajectories):
        p.error(f"--trainer {args.trainer} takes --grpo-rows, not --trajectories")
    if args.init_adapter and (
        args.trainer not in ("offline-grpo-adv", "sft")
        or not (args.init_adapter / "adapter_model.safetensors").is_file()
    ):
        p.error(
            "--init-adapter takes an adapter dir with adapter_model.safetensors, for --trainer offline-grpo-adv or sft"
        )
    return args


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def check_train_rollouts(paths: list[Path]) -> None:
    """Refuse any file that is not a train-split rollout of the base model."""
    from wallfacer.rft.to_sft import read_trajectories  # noqa: PLC0415 - local side only

    for path in paths:
        meta, _ = read_trajectories(path)
        if meta.get("split") != "train":
            raise SystemExit(f"{path}: a {meta.get('split')!r} split rollout; Stage B trains on train rollouts only")
        if meta.get("model") != BASE_MODEL and (meta.get("rollout") or {}).get("model_name") != BASE_MODEL:
            raise SystemExit(f"{path}: rolled out by {meta.get('model')!r}, not {BASE_MODEL}")


def stage_rows(paths: list[Path], row_paths: list[Path], label: str) -> tuple[Path, dict]:
    """Convert to STAGE_ROOT/<label>/rows.jsonl; returns (rows file, conversion report)."""
    from wallfacer.rft.to_sft import convert, write_rows  # noqa: PLC0415 - local side only

    rows, _, report = convert(paths, row_paths)
    if not rows:
        raise SystemExit("the filter kept no turn rows")
    out = STAGE_ROOT / label / "rows.jsonl"
    write_rows(out, rows)
    report["row_chars"] = sum(len(row["prompt"]) + len(row["tools"]) for row in rows)
    return out, report


def stage_ready_rows(path: Path, label: str) -> tuple[Path, dict]:
    """Copy ready SFT turn rows ({prompt, tools}, kimi_sft.py build) to STAGE_ROOT/<label>/rows.jsonl; the report is
    the build.report.json beside them, when there is one, plus the row count and characters."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or any(set(row) != {"prompt", "tools"} for row in rows):
        raise SystemExit(f"{path}: not a file of {{prompt, tools}} SFT rows")
    built = path.parent / "build.report.json"
    report = json.loads(built.read_text()) if built.is_file() else {}
    report.update(
        {"source": str(path), "rows": len(rows), "row_chars": sum(len(r["prompt"]) + len(r["tools"]) for r in rows)}
    )
    out = STAGE_ROOT / label / "rows.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out)
    return out, report


def stage_grpo_rows(path: Path, label: str, *, given: bool = False) -> tuple[Path, dict]:
    """Check the offline GRPO groups and copy them to STAGE_ROOT/<label>/rows.jsonl; returns (rows file, report).
    `row_chars` counts what one epoch forwards: every completion of a group with two or more distinct rewards (or,
    `given`, any non-zero given advantage), each with its prompt and tools."""
    groups = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    report = {"source": str(path), "groups": len(groups), "completions": 0, "degenerate_groups": 0, "row_chars": 0}
    if given:
        report["groups_with_given_advantages"] = 0
    for i, row in enumerate(groups):
        keys = set(row)
        allowed = GRPO_KEYS | GIVEN_KEYS if given else GRPO_KEYS
        if not GRPO_KEYS <= keys <= allowed or not isinstance(row["prompt"], list):
            extra = f" (plus {sorted(GIVEN_KEYS)})" if given else ""
            raise SystemExit(
                f"{path}:{i + 1}: not a {{prompt, completions, rewards, tools}}{extra} row with a message list"
            )
        if len(row["completions"]) != len(row["rewards"]):
            raise SystemExit(f"{path}:{i + 1}: {len(row['completions'])} completions, {len(row['rewards'])} rewards")
        advantages = row.get("advantages")
        if advantages is not None and len(advantages) != len(row["completions"]):
            raise SystemExit(f"{path}:{i + 1}: {len(advantages)} advantages, {len(row['completions'])} completions")
        report["completions"] += len(row["completions"])
        if advantages is not None:
            report["groups_with_given_advantages"] += 1
        if (not any(advantages)) if advantages is not None else len(set(row["rewards"])) < 2:
            report["degenerate_groups"] += 1
            continue
        context = len(json.dumps(row["prompt"], ensure_ascii=False)) + len(row["tools"])
        report["row_chars"] += sum(context + len(json.dumps(c, ensure_ascii=False)) for c in row["completions"])
    if report["groups"] == report["degenerate_groups"]:
        raise SystemExit(f"{path}: no group has two distinct rewards; there is nothing to train")
    out = STAGE_ROOT / label / "rows.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out)
    return out, report


ARGS = _parse(sys.argv[1:]) if modal.is_local() and __name__ == "__main__" else None
if ARGS is not None:
    if ARGS.go and (dirty := _git("status", "--porcelain", "--", *SHIPPED).strip()):
        raise SystemExit(f"--go needs wallfacer/rft, the configs and the template committed; uncommitted:\n{dirty}")
    TRAINER = TRAINERS[ARGS.trainer]
    REV = _git("rev-parse", "--short=12", "HEAD").strip()
    LABEL = f"{TRAINER['label']}-{REV}-{time.strftime('%m%d-%H%M', time.gmtime())}"
    if ARGS.trainer == "sft" and ARGS.sft_rows:
        ROWS, REPORT = stage_ready_rows(ARGS.sft_rows, LABEL)
    elif ARGS.trainer == "sft":
        check_train_rollouts(ARGS.trajectories)
        ROWS, REPORT = stage_rows(ARGS.trajectories, ARGS.rows, LABEL)
    else:
        ROWS, REPORT = stage_grpo_rows(ARGS.grpo_rows, LABEL, given=ARGS.trainer == "offline-grpo-adv")
    TIMEOUT_S = int(ARGS.max_usd / USD_PER_HOUR * 3600)
else:  # inside a container (or imported): the definitions below only have to name the same functions
    TRAINER, REV, LABEL, ROWS, REPORT, TIMEOUT_S = TRAINERS["sft"], "", "", None, {}, 3600

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    # The image's triton 3.6.0 + fla 0.6.0 refuse Qwen3.6's gated delta rule backward on Hopper (fla #640: wrong
    # results with triton 3.4-3.7.0); with tilelang installed fla routes chunk_bwd_dqkwg to it. Probed on an H200:
    # torch/triton unchanged, grads within 0.5% of an fp32 recurrence (bf16 level).
    .pip_install("tilelang==0.1.16")
    .env(
        {"PYTHONPATH": WORKSPACE, "HALO_IN_CONTAINER": "1", "OMP_NUM_THREADS": str(SFT_CPU)}
        | ({"WALLFACER_INIT_ADAPTER": REMOTE_INIT_ADAPTER} if ARGS is not None and ARGS.init_adapter else {})
    )
    .add_local_file(REPO / TEMPLATE, f"{WORKSPACE}/{TEMPLATE}")
)
for _trainer in TRAINERS.values():
    image = image.add_local_file(REPO / _trainer["config"], f"{WORKSPACE}/{_trainer['config']}")
for _name in PATCH_FILES:
    image = image.add_local_file(REPO / _name, f"{WORKSPACE}/{_name}")
if ROWS is not None:
    image = image.add_local_file(ROWS, REMOTE_ROWS)
if ARGS is not None and ARGS.init_adapter:
    image = image.add_local_file(
        ARGS.init_adapter / "adapter_model.safetensors", f"{REMOTE_INIT_ADAPTER}/adapter_model.safetensors"
    )
app = modal.App("wallfacer-rft-sft")


@app.function(
    image=image, gpu="H200", cpu=SFT_CPU, memory=(SFT_MEM_GIB * 1024, SFT_MEM_LIMIT_GIB * 1024), timeout=TIMEOUT_S
)
def train(trainer: str, overrides: list[str], deadline_s: int) -> dict[str, bytes]:
    """The trainer on its shipped config and the rows; returns the last checkpoint's adapter files,
    trainer_state.json, the log tail and metrics.json (FAILED on a non-zero exit or the deadline)."""
    spec = TRAINERS[trainer]
    t0 = time.monotonic()
    command = spec["command"]
    if trainer == "sft" and os.environ.get("WALLFACER_INIT_ADAPTER"):  # warm start (wallfacer/rft/sft_warm.py)
        command = ["python", "wallfacer/rft/sft_warm.py"]
    cmd = [*command, f"{WORKSPACE}/{spec['config']}", *overrides]
    log_name = f"{trainer}.log"
    log_path = Path("/tmp") / log_name
    files: dict[str, bytes] = {}
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)  # noqa: T201 - the Modal log
            log.write(line)
            if time.monotonic() - t0 > deadline_s:
                proc.terminate()
                files["FAILED"] = f"stopped at the {deadline_s} s deadline".encode()
                break
        code = proc.wait()
    if code != 0 and "FAILED" not in files:
        files["FAILED"] = f"{' '.join(spec['command'])} exited {code}".encode()
    wall_s = time.monotonic() - t0
    checkpoints = sorted(Path(spec["output_dir"]).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if checkpoints:
        last = checkpoints[-1]
        for name in ADAPTER_FILES:
            if (last / name).is_file():
                files[f"adapter/{name}"] = (last / name).read_bytes()
        if (last / "trainer_state.json").is_file():
            files["trainer_state.json"] = (last / "trainer_state.json").read_bytes()
        for earlier in checkpoints[:-1]:  # the epoch checkpoints before the last (save_strategy: epoch)
            for name in ADAPTER_FILES:
                if (earlier / name).is_file():
                    files[f"{earlier.name}/{name}"] = (earlier / name).read_bytes()
    elif "FAILED" not in files:
        files["FAILED"] = b"no checkpoint was saved"
    files[log_name] = log_path.read_bytes()[-400_000:]
    files["metrics.json"] = json.dumps(
        {
            f"{trainer.replace('-', '_')}_wall_s": round(wall_s, 1),
            "checkpoint": checkpoints[-1].name if checkpoints else None,
            "usd_bound_for_wall": round(wall_s * USD_PER_HOUR / 3600, 3),
        },
        indent=2,
    ).encode()
    return files


def _print_report() -> None:
    if ARGS.trainer == "sft" and ARGS.sft_rows:
        print(f"  {REPORT['rows']} ready turn rows from {REPORT['source']}")  # noqa: T201
    elif ARGS.trainer == "sft":
        print(  # noqa: T201
            f"  {REPORT['episodes']} episodes, {REPORT['kept']} kept {REPORT['kept_by_slice']}, dropped {REPORT['dropped']}"
        )
        print(  # noqa: T201
            f"  {REPORT['rows']} turn rows ({REPORT['rows_with_reasoning']} with reasoning), skipped {REPORT['skipped_turns']}"
        )
    else:
        print(  # noqa: T201
            f"  {REPORT['groups']} groups, {REPORT['completions']} completions, {REPORT['degenerate_groups']} groups "
            "with a single reward (dropped)"
        )


def main() -> None:
    assert ARGS is not None
    tokens = REPORT["row_chars"] / PLAN_CHARS_PER_TOKEN
    epochs = ARGS.epochs or TRAINER["epochs"]
    expected_s = PLAN_SETUP_S + epochs * tokens / ARGS.plan_tok_per_s
    expected_usd = expected_s / 3600 * USD_PER_HOUR
    print(f"{LABEL}: LoRA {ARGS.trainer} of {BASE_MODEL} ({TRAINER['config']}), HEAD {REV}")  # noqa: T201
    print(f"  rows: {ROWS}")  # noqa: T201
    if ARGS.init_adapter:
        print(f"  LoRA initialised from {ARGS.init_adapter}")  # noqa: T201
    _print_report()
    print(  # noqa: T201
        f"  about {tokens / 1e6:.2f}M tokens per epoch x {epochs:g} epochs; expected {expected_s / 3600:.2f} h = "
        f"${expected_usd:.2f} (setup {PLAN_SETUP_S:.0f} s, {ARGS.plan_tok_per_s:.0f} tok/s, {PLAN_CHARS_PER_TOKEN} chars "
        "per token)"
    )
    print(f"  hard timeout {TIMEOUT_S} s; the trainer stopped at {TIMEOUT_S - LOG_GRACE_S} s")  # noqa: T201
    print(f"  cost bound: {TIMEOUT_S / 3600:.2f} h x ${USD_PER_HOUR:.3f}/h = ${TIMEOUT_S / 3600 * USD_PER_HOUR:.2f}")  # noqa: T201
    if expected_s > TIMEOUT_S - LOG_GRACE_S:
        msg = f"the expected run (${expected_usd:.2f}) exceeds --max-usd ${ARGS.max_usd:.2f}: fewer --epochs"
        if ARGS.go:
            raise SystemExit(msg)
        print(f"  warning: {msg}")  # noqa: T201
    if not ARGS.go:
        print("dry run: pass --go to run on Modal")  # noqa: T201
        return
    overrides = [f"--num_train_epochs={ARGS.epochs}"] if ARGS.epochs else []
    if ARGS.lr:
        overrides.append(f"--learning_rate={ARGS.lr}")
    if ARGS.kl_beta is not None:
        overrides.append(f"--kl_beta={ARGS.kl_beta}")
    if ARGS.warmup_ratio is not None:  # Halo has no warmup_ratio: steps from packed 32k rows x 4 accumulation
        warmup_steps = math.ceil(ARGS.warmup_ratio * tokens * epochs / (32768 * 4))
        overrides.append(f"--warmup_steps={warmup_steps}")
        print(f"  warmup: {warmup_steps} steps")  # noqa: T201
    t0 = time.monotonic()
    with modal.enable_output(), app.run():
        files = train.remote(ARGS.trainer, overrides, TIMEOUT_S - LOG_GRACE_S)
    local_s = time.monotonic() - t0
    metrics = json.loads(files.get("metrics.json", b"{}"))
    metrics.update(
        {
            "rev": REV,
            "trainer": ARGS.trainer,
            "learning_rate_override": ARGS.lr,
            "warmup_ratio_override": ARGS.warmup_ratio,
            "kl_beta_override": ARGS.kl_beta,
            "init_adapter": str(ARGS.init_adapter) if ARGS.init_adapter else None,
            "local_wall_s": round(local_s, 1),
            "usd_upper_bound": round(local_s * USD_PER_HOUR / 3600, 3),
            "plan_tokens_per_epoch": round(tokens),
        }
    )
    files["metrics.json"] = json.dumps(metrics, indent=2).encode()
    files["rows.report.json"] = json.dumps(REPORT, indent=2).encode()
    records, adapter = RESULTS_RFT / LABEL, STAGE_ROOT / LABEL / "adapter"
    records.mkdir(parents=True, exist_ok=True)
    adapter.mkdir(parents=True, exist_ok=True)
    for name, blob in files.items():
        if name.startswith("adapter/"):
            path = adapter / name.removeprefix("adapter/")
        elif name.startswith("checkpoint-"):  # an earlier epoch's adapter, beside the last one
            path = STAGE_ROOT / LABEL / name
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path = records / name
        path.write_bytes(blob)
    for key, value in metrics.items():
        print(f"  {key}: {value}")  # noqa: T201
    print(f"wrote records to {records} and the adapter to {adapter}")  # noqa: T201
    if (adapter / "adapter_config.json").is_file():
        print(f"  serve: modal_eval.py --model lora --adapter-dir {adapter}")  # noqa: T201
        print(f"  keep: hf buckets sync {adapter} hf://buckets/Brownian/wallfacer-runs/rft/{LABEL}/adapter")  # noqa: T201
    if "FAILED" in files:
        raise SystemExit(f"the run failed: {files['FAILED'].decode()}; see {records / f'{ARGS.trainer}.log'}")


if __name__ == "__main__":
    main()
