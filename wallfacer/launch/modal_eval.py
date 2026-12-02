"""Phase 5 own-model eval on Modal: vLLM on 1 H200 serves the base model or base + our LoRA, and wallfacer/eval.py
scores it on the frozen test split for N seeds.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py \
        --model base|lora [--adapter-dir DIR] [--seeds 3] [--num-rows 200] [--max-usd 25] [--go]

Without --go (the default) it builds the local snapshot, checks the test file's sha256 and prints the plan, the hard
timeout and the cost bound; nothing runs on Modal.

- Code: wallfacer/ and the Qwen3.6 chat template as committed at HEAD (git archive, so worktree edits stay out),
  shipped with add_local_dir / add_local_file. No Modal Volume anywhere.
- Episodes: test.jsonl from $WALLFACER_DATA (default ~/.cache/wallfacer/data), checked here against HEAD's
  wallfacer/data/SHA256SUMS and again by eval.py in the container, shipped with add_local_file.
- Adapter (--model lora): a local copy of the checkpoint directory, fetched first from the private bucket with
  `hf buckets sync hf://buckets/Brownian/wallfacer-runs/runs/<run>/checkpoint-<N> <dir>` (free to download).
- Layout: one GPU function in Halo's vLLM image runs `vllm serve` behind a Modal tunnel with a per-run API key, and
  calls one CPU function in Halo's hopper image (eval.py needs Halo, the vLLM image does not carry it) that runs
  eval.py once per seed against the tunnel. Both get the same hard timeout.
- Timeout: --max-usd / (H200 $4.99/h + the eval container's 4 CPU x $0.047/h + 16 GiB x $0.008/h), so the GPU and
  the CPU container together stay under the cap even if both run to the limit.
- Records: per seed the eval_env report (--output_path) and trajectories (--save_trajectories), plus the vLLM log
  tail, written under wallfacer/results/phase5/<run>/.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("WALLFACER_DATA", "~/.cache/wallfacer/data")).expanduser()
SNAPSHOT_ROOT = Path.home() / ".cache" / "wallfacer" / "eval-src"
RESULTS = REPO / "wallfacer" / "results" / "phase5"
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
TRAIN_CONFIG = "wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml"
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
LORA_NAME = "wallfacer"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
WORKSPACE = "/workspace"
REMOTE_TEST = "/wfdata/test.jsonl"
REMOTE_ADAPTER = "/adapter"
REMOTE_TEMPLATE = "/wf/qwen3.6-reasoning-effort.jinja"
PORT = 8000
EVAL_CPU, EVAL_MEM_GIB = 4, 16
USD_PER_HOUR = 4.99 + EVAL_CPU * 0.047 + EVAL_MEM_GIB * 0.008


def _parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("base", "lora"), required=True, help="Base model, or base + --adapter-dir.")
    p.add_argument("--adapter-dir", type=Path, default=None, help="Local LoRA checkpoint dir (with --model lora).")
    p.add_argument("--seeds", type=int, default=3, help="Seeds 0..N-1, one eval.py pass each.")
    p.add_argument("--num-rows", type=int, default=200, help="Test rows per seed (eval.py --num_rows).")
    p.add_argument("--max-usd", type=float, default=25.0, help="Cost cap; sets the hard timeout of both functions.")
    p.add_argument("--go", action="store_true", help="Run on Modal (default: dry run).")
    args = p.parse_args(argv)
    if (args.model == "lora") != (args.adapter_dir is not None):
        p.error("--adapter-dir goes with --model lora, and only with it")
    if args.adapter_dir is not None and not (args.adapter_dir / "adapter_config.json").is_file():
        p.error(f"{args.adapter_dir} holds no adapter_config.json")
    return args


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True).stdout


def _snapshot() -> tuple[str, Path]:
    """wallfacer/ and the chat template at HEAD, extracted fresh; returns (short rev, snapshot dir)."""
    rev = _git("rev-parse", "--short=12", "HEAD").decode().strip()
    snap = SNAPSHOT_ROOT / rev
    shutil.rmtree(snap, ignore_errors=True)
    snap.mkdir(parents=True)
    subprocess.run(["tar", "-x", "-C", str(snap)], input=_git("archive", "HEAD", "wallfacer", TEMPLATE), check=True)
    return rev, snap


def _check_test_file(snap: Path) -> str:
    sums = {}
    for line in (snap / "wallfacer" / "data" / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip()] = digest
    got = hashlib.sha256((DATA / "test.jsonl").read_bytes()).hexdigest()
    if sums.get("test.jsonl") != got:
        raise SystemExit(f"{DATA / 'test.jsonl'} sha256 {got} != HEAD's SHA256SUMS ({sums.get('test.jsonl')})")
    return got


ARGS = _parse(sys.argv[1:]) if modal.is_local() and __name__ == "__main__" else None
if ARGS is not None:
    REV, SNAP = _snapshot()
    TEST_SHA = _check_test_file(SNAP)
    TIMEOUT_S = int(ARGS.max_usd / USD_PER_HOUR * 3600)
else:  # inside a container (or imported): the definitions below only have to name the same functions
    REV, SNAP, TEST_SHA, TIMEOUT_S = "", SNAPSHOT_ROOT / "unused", "", 3600

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .env({"VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"})
    .add_local_file(SNAP / TEMPLATE, REMOTE_TEMPLATE)
)
if ARGS is not None and ARGS.adapter_dir is not None:
    vllm_image = vllm_image.add_local_dir(ARGS.adapter_dir, REMOTE_ADAPTER)
eval_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": WORKSPACE, "OMP_NUM_THREADS": str(EVAL_CPU), "HALO_IN_CONTAINER": "1"})
    .add_local_dir(SNAP / "wallfacer", f"{WORKSPACE}/wallfacer")
    .add_local_file(SNAP / TEMPLATE, f"{WORKSPACE}/{TEMPLATE}")
    .add_local_file(DATA / "test.jsonl", REMOTE_TEST)
)
app = modal.App("wallfacer-phase5-eval")


@app.function(image=eval_image, cpu=EVAL_CPU, memory=EVAL_MEM_GIB * 1024, timeout=TIMEOUT_S)
def run_eval(base_url: str, api_key: str, served: str, seeds: int, num_rows: int) -> dict[str, bytes]:
    out = Path("/tmp/phase5")
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {}
    for seed in range(seeds):
        cmd = [
            "python", "wallfacer/eval.py", "--model", served, "--seed", str(seed), "--base_url", base_url,
            "--split", "test", "--dataset", REMOTE_TEST, "--num_rows", str(num_rows), "--api_key", api_key,
            "--training_config", TRAIN_CONFIG, "--output_path", str(out / f"seed{seed}.json"),
            "--save_trajectories", str(out / f"seed{seed}.trajectories.jsonl"),
        ]  # fmt: skip
        log = subprocess.run(cmd, cwd=WORKSPACE, capture_output=True, text=True)
        files[f"seed{seed}.log"] = (log.stdout + log.stderr).replace(api_key, "***").encode()
        for path in out.glob(f"seed{seed}.*"):
            files[path.name] = path.read_bytes()
        if log.returncode != 0:
            files[f"seed{seed}.FAILED"] = str(log.returncode).encode()
            break
    return files


@app.function(image=vllm_image, gpu="H200", timeout=TIMEOUT_S)
def serve_and_eval(lora: bool, seeds: int, num_rows: int) -> dict[str, bytes]:
    api_key = secrets.token_urlsafe(24)
    cmd = [
        "vllm", "serve", BASE_MODEL, "--port", str(PORT), "--api-key", api_key, "--max-model-len", "32768",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
        "--chat-template", REMOTE_TEMPLATE, "--enable-prefix-caching",
    ]  # fmt: skip
    served = BASE_MODEL
    if lora:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{LORA_NAME}={REMOTE_ADAPTER}"]
        served = LORA_NAME
    log_path = Path("/tmp/vllm.log")
    with log_path.open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        import urllib.request  # noqa: PLC0415 - container-only path

        while True:
            if server.poll() is not None:
                return {"vllm.log": log_path.read_bytes()[-200_000:], "FAILED": b"vllm serve exited"}
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except OSError:
                time.sleep(10)
        with modal.forward(PORT) as tunnel:
            files = run_eval.remote(f"{tunnel.url}/v1", api_key, served, seeds, num_rows)
    finally:
        server.terminate()
        server.wait(timeout=60)
    files["vllm.log"] = log_path.read_bytes()[-200_000:].replace(api_key.encode(), b"***")
    return files


def main() -> None:
    assert ARGS is not None
    label = f"{ARGS.model}-{REV}-{time.strftime('%m%d-%H%M', time.gmtime())}"
    print(f"Phase 5 eval {label}: {BASE_MODEL}" + (f" + LoRA {ARGS.adapter_dir}" if ARGS.adapter_dir else ""))  # noqa: T201
    print(f"  code: wallfacer/ at HEAD {REV} ({SNAP}); test.jsonl sha256 {TEST_SHA} (matches SHA256SUMS)")  # noqa: T201
    print(f"  seeds 0..{ARGS.seeds - 1} x {ARGS.num_rows} rows; hard timeout {TIMEOUT_S} s on each function")  # noqa: T201
    print(f"  cost bound: {TIMEOUT_S / 3600:.2f} h x ${USD_PER_HOUR:.3f}/h = ${TIMEOUT_S / 3600 * USD_PER_HOUR:.2f}")  # noqa: T201
    if not ARGS.go:
        print("dry run: pass --go to run on Modal")  # noqa: T201
        return
    with modal.enable_output(), app.run():
        files = serve_and_eval.remote(ARGS.model == "lora", ARGS.seeds, ARGS.num_rows)
    dest = RESULTS / label
    dest.mkdir(parents=True, exist_ok=True)
    for name, blob in files.items():
        (dest / name).write_bytes(blob)
    print(f"wrote {len(files)} files to {dest}")  # noqa: T201
    if any(name.endswith("FAILED") for name in files):
        raise SystemExit("a step failed; see the logs there")


if __name__ == "__main__":
    main()
