"""RFT Stage B on Modal (ENDGAME-PLAN.md section 8.6): LoRA SFT of Qwen3.6-35B-A3B on its own kept Stage A turns,
with Halo's SFT trainer on 1 H200 in Halo's hopper image.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_sft.py \
        --trajectories wallfacer/results/rft/stageA-<rev>-<time>/pass0.trajectories.jsonl [... pass1 ...] \
        [--rows ROWS.jsonl ...] [--epochs N] [--max-usd 7] [--go]

- Rows: the trajectory files are converted here with wallfacer/rft/to_sft.py (the 8.6 filter, one row per assistant
  turn) into $WALLFACER_SFT_STAGE/<run>/rows.jsonl (default ~/.cache/wallfacer/rft-sft). --rows names the Stage A
  row files they were rolled out on, whose `sophon` field is each episode's stratum (default: to_sft's
  stageA-decay.jsonl and stageA-collider.jsonl). Every file must be a train-split rollout of the base model (its
  meta line says so); a dev or test file is refused, so the dev smoke trajectories can never be trained on.
- Image: Halo's hopper image with the rows, wallfacer/configs/wallfacer-qwen36-rft-sft.yaml and the Qwen3.6 chat
  template added (add_local_file). No Modal Volume: the base weights download from the Hub inside the container
  (the repo is not gated) and the adapter comes back as bytes.
- Run: `python scripts/training/sft.py <config>` in /workspace (single process), its log streamed to the Modal log.
- Output: the last checkpoint's adapter (adapter_config.json, adapter_model.safetensors and the tokenizer files) to
  $WALLFACER_SFT_STAGE/<run>/adapter/ (out of git: tens of MB), servable with `modal_eval.py --model lora
  --adapter-dir <that dir>`; the conversion report, trainer_state.json, metrics.json and the log tail to
  wallfacer/results/rft/<run>/.
- Timeout: --max-usd / (H200 $4.99/h + 8 CPU x $0.047/h + 128 GiB x $0.008/h, the memory limit), so the run stays
  under the cap even at the limit; sft.py itself is stopped 3 minutes earlier so its log still comes back.
- Without --go (the default) it converts the rows, prints the plan, the expected time and $ and the cost bound;
  nothing runs on Modal. --go refuses uncommitted edits to the converter, the config or the template.
"""

from __future__ import annotations

import argparse
import json
import os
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
CONFIG = "wallfacer/configs/wallfacer-qwen36-rft-sft.yaml"
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
SHIPPED = ("wallfacer/rft", CONFIG, TEMPLATE)
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
WORKSPACE = "/workspace"
REMOTE_ROWS = f"{WORKSPACE}/rft/rows.jsonl"  # the config's dataset entry, relative to WORKSPACE
OUTPUT_DIR = f"{WORKSPACE}/checkpoints/wallfacer-qwen36-rft-lora"  # the config's output_dir
SFT_CPU, SFT_MEM_GIB, SFT_MEM_LIMIT_GIB = 8, 32, 128
GPU_USD_PER_HOUR = 4.99
USD_PER_HOUR = GPU_USD_PER_HOUR + SFT_CPU * 0.047 + SFT_MEM_LIMIT_GIB * 0.008
DEFAULT_MAX_USD = 7.0
LOG_GRACE_S = 180
# Planning figures, ENDGAME-PLAN.md 8.6 and the final report: characters of a row's `prompt` JSON per token (2.46 on
# the dev smoke rows under the Qwen3.6 tokenizer, rounded down so tokens are overestimated), H200 LoRA training
# tokens per second (Halo's B300 EP1 Qwen3.6 rate scaled to H200 bf16 peak, then down), and the time to pull the
# image, download 67 GB of weights, load and warm the kernels.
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
    p.add_argument("--trajectories", type=Path, nargs="+", required=True, help="Stage A pass<i>.trajectories.jsonl.")
    p.add_argument("--rows", type=Path, nargs="+", default=list(STAGE_A_ROWS), help="The Stage A row files (strata).")
    p.add_argument("--epochs", type=float, default=None, help="Override the config's num_train_epochs (2).")
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="Cost cap; sets the hard timeout.")
    p.add_argument("--go", action="store_true", help="Run on Modal (default: dry run).")
    args = p.parse_args(argv)
    if args.max_usd <= 0 or (args.epochs is not None and args.epochs <= 0):
        p.error("--max-usd and --epochs must be positive")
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


ARGS = _parse(sys.argv[1:]) if modal.is_local() and __name__ == "__main__" else None
if ARGS is not None:
    if ARGS.go and (dirty := _git("status", "--porcelain", "--", *SHIPPED).strip()):
        raise SystemExit(f"--go needs the converter, config and template committed; uncommitted:\n{dirty}")
    REV = _git("rev-parse", "--short=12", "HEAD").strip()
    LABEL = f"sft-{REV}-{time.strftime('%m%d-%H%M', time.gmtime())}"
    check_train_rollouts(ARGS.trajectories)
    ROWS, REPORT = stage_rows(ARGS.trajectories, ARGS.rows, LABEL)
    TIMEOUT_S = int(ARGS.max_usd / USD_PER_HOUR * 3600)
else:  # inside a container (or imported): the definitions below only have to name the same functions
    REV, LABEL, ROWS, REPORT, TIMEOUT_S = "", "", None, {}, 3600

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    # The image's triton 3.6.0 + fla 0.6.0 refuse Qwen3.6's gated delta rule backward on Hopper (fla #640: wrong
    # results with triton 3.4-3.7.0); with tilelang installed fla routes chunk_bwd_dqkwg to it. Probed on an H200:
    # torch/triton unchanged, grads within 0.5% of an fp32 recurrence (bf16 level).
    .pip_install("tilelang==0.1.16")
    .env({"PYTHONPATH": WORKSPACE, "HALO_IN_CONTAINER": "1", "OMP_NUM_THREADS": str(SFT_CPU)})
    .add_local_file(REPO / CONFIG, f"{WORKSPACE}/{CONFIG}")
    .add_local_file(REPO / TEMPLATE, f"{WORKSPACE}/{TEMPLATE}")
)
if ROWS is not None:
    image = image.add_local_file(ROWS, REMOTE_ROWS)
app = modal.App("wallfacer-rft-sft")


@app.function(
    image=image, gpu="H200", cpu=SFT_CPU, memory=(SFT_MEM_GIB * 1024, SFT_MEM_LIMIT_GIB * 1024), timeout=TIMEOUT_S
)
def train(overrides: list[str], deadline_s: int) -> dict[str, bytes]:
    """sft.py on the shipped config and rows; returns the last checkpoint's adapter files, trainer_state.json, the
    log tail and metrics.json (FAILED on a non-zero exit or the deadline)."""
    t0 = time.monotonic()
    cmd = ["python", "scripts/training/sft.py", f"{WORKSPACE}/{CONFIG}", *overrides]
    log_path = Path("/tmp/sft.log")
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
        files["FAILED"] = f"sft.py exited {code}".encode()
    wall_s = time.monotonic() - t0
    checkpoints = sorted(Path(OUTPUT_DIR).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if checkpoints:
        last = checkpoints[-1]
        for name in ADAPTER_FILES:
            if (last / name).is_file():
                files[f"adapter/{name}"] = (last / name).read_bytes()
        if (last / "trainer_state.json").is_file():
            files["trainer_state.json"] = (last / "trainer_state.json").read_bytes()
    elif "FAILED" not in files:
        files["FAILED"] = b"no checkpoint was saved"
    files["sft.log"] = log_path.read_bytes()[-400_000:]
    files["metrics.json"] = json.dumps(
        {
            "sft_wall_s": round(wall_s, 1),
            "checkpoint": checkpoints[-1].name if checkpoints else None,
            "usd_bound_for_wall": round(wall_s * USD_PER_HOUR / 3600, 3),
        },
        indent=2,
    ).encode()
    return files


def main() -> None:
    assert ARGS is not None
    tokens = REPORT["row_chars"] / PLAN_CHARS_PER_TOKEN
    epochs = ARGS.epochs or 2.0
    expected_s = PLAN_SETUP_S + epochs * tokens / PLAN_TOK_PER_S
    expected_usd = expected_s / 3600 * USD_PER_HOUR
    print(f"{LABEL}: LoRA SFT of {BASE_MODEL} ({CONFIG}), HEAD {REV}")  # noqa: T201
    print(f"  rows: {ROWS}")  # noqa: T201
    print(  # noqa: T201
        f"  {REPORT['episodes']} episodes, {REPORT['kept']} kept {REPORT['kept_by_slice']}, dropped {REPORT['dropped']}"
    )
    print(  # noqa: T201
        f"  {REPORT['rows']} turn rows ({REPORT['rows_with_reasoning']} with reasoning), skipped {REPORT['skipped_turns']}"
    )
    print(  # noqa: T201
        f"  about {tokens / 1e6:.2f}M tokens per epoch x {epochs:g} epochs; expected {expected_s / 3600:.2f} h = "
        f"${expected_usd:.2f} (setup {PLAN_SETUP_S:.0f} s, {PLAN_TOK_PER_S:.0f} tok/s, {PLAN_CHARS_PER_TOKEN} chars "
        "per token)"
    )
    print(f"  hard timeout {TIMEOUT_S} s; sft.py stopped at {TIMEOUT_S - LOG_GRACE_S} s")  # noqa: T201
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
    t0 = time.monotonic()
    with modal.enable_output(), app.run():
        files = train.remote(overrides, TIMEOUT_S - LOG_GRACE_S)
    local_s = time.monotonic() - t0
    metrics = json.loads(files.get("metrics.json", b"{}"))
    metrics.update(
        {
            "rev": REV,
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
        (adapter / name.removeprefix("adapter/") if name.startswith("adapter/") else records / name).write_bytes(blob)
    for key, value in metrics.items():
        print(f"  {key}: {value}")  # noqa: T201
    print(f"wrote records to {records} and the adapter to {adapter}")  # noqa: T201
    if (adapter / "adapter_config.json").is_file():
        print(f"  serve: modal_eval.py --model lora --adapter-dir {adapter}")  # noqa: T201
        print(f"  keep: hf buckets sync {adapter} hf://buckets/Brownian/wallfacer-runs/rft/{LABEL}/adapter")  # noqa: T201
    if "FAILED" in files:
        raise SystemExit(f"the run failed: {files['FAILED'].decode()}; see {records / 'sft.log'}")


if __name__ == "__main__":
    main()
