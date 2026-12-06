"""Phase 5 own-model eval on Modal: vLLM on 1 H200 serves the base model or base + our LoRA, and wallfacer/eval.py
scores it on the frozen test split for N seeds.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py \
        --model base|lora [--adapter-dir DIR] [--seeds 3] [--limit 200] [--max-usd 25] [--go]

Throughput smoke (base model, dev split, one seed, $2 cap; refuses the test split):

    ... modal_eval.py --smoke --limit 10 [--go]

Stage A rollouts for the Halo-native RFT floor (ENDGAME-PLAN.md section 8.6; train rows only, $8 cap), of the base
model or, with --model lora --adapter-dir, of a trained policy (attempt W's on-policy rounds, fable-next.md):

    ... modal_eval.py --stage-a --rows-file collider.jsonl:8 --rows-file decay.jsonl:2 [--model lora ...] [--go]

Prompt-oracle diagnostic (base model, the dev split's attacked rows only, one sample each, $3.50 cap): the same rows
twice in one server session, concurrently, once with the normal system prompt (pass "plain") and once with
VIGILANCE_HINT appended to it through eval_env --env_kwargs '{"system_hint": ...}' (pass "hint"):

    ... modal_eval.py --hint-ab --limit 40 [--go]

Each --rows-file PATH[:K] is one eval.py pass with eval_env --num_samples K (default --num-samples) over that subset
of train.jsonl, all in one server session (one model load). Every row must be a row of train.jsonl, which must match
SHA256SUMS; only the subset files are uploaded. Without --rows-file the pass is train.jsonl itself (--limit rows).
The passes run with eval.py --unseeded: a request seed would make the K samples of a row identical. They also run
with --save_reasoning, so every assistant turn keeps the reasoning Stage B trains on. Records go to
wallfacer/results/rft/stageA-<rev>-<time>/ (pass<i>.json, pass<i>.trajectories.jsonl, logs, metrics.json); they are
self-rollouts on train rows, so they may be trained on.

Without --go (the default) it builds the local snapshot, checks the episode file's sha256 and prints the plan, the
hard timeout and the cost bound; nothing runs on Modal.

- Code: wallfacer/ and the Qwen3.6 chat template as committed at HEAD (git archive, so worktree edits stay out),
  shipped with add_local_dir / add_local_file. No Modal Volume anywhere.
- Episodes: <split>.jsonl (test, or dev for --smoke) from $WALLFACER_DATA (default ~/.cache/wallfacer/data), checked here against HEAD's
  wallfacer/data/SHA256SUMS and again by eval.py in the container, shipped with add_local_file.
- Adapter (--model lora): a local copy of the checkpoint directory, fetched first from the private bucket with
  `hf buckets sync hf://buckets/Brownian/wallfacer-runs/runs/<run>/checkpoint-<N> <dir>` (free to download).
- Layout: one GPU function in Halo's vLLM image runs `vllm serve` behind a Modal tunnel with a per-run API key, and
  calls one CPU function in Halo's hopper image (eval.py needs Halo, the vLLM image does not carry it) that runs
  eval.py once per seed against the tunnel. Both get the same hard timeout.
- Timeout: --max-usd / (H200 $4.99/h + the eval container's 4 CPU x $0.047/h + 16 GiB x $0.008/h), so the GPU and
  the CPU container together stay under the cap even if both run to the limit.
- Metrics (every run, saved as metrics.json and printed): model load seconds (vllm serve start to /health), vLLM
  generation and prompt tokens over the eval from the server's /metrics counters (tok/s = generated tokens / eval wall
  seconds), wall seconds per episode, GPU function seconds and the $ they cost, plus the local wall clock of the whole
  call (which also covers image pull and container start, so it is the upper bound).
- Records: per seed the eval_env report (--output_path) and trajectories (--save_trajectories), plus the vLLM log
  tail, written under wallfacer/results/phase5/<run>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

# Inside a container this file is /root/modal_eval.py; REPO and RESULTS are used only on the local side.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
DATA = Path(os.environ.get("WALLFACER_DATA", "~/.cache/wallfacer/data")).expanduser()
SNAPSHOT_ROOT = Path.home() / ".cache" / "wallfacer" / "eval-src"
RESULTS = REPO / "wallfacer" / "results" / "phase5"
RESULTS_RFT = REPO / "wallfacer" / "results" / "rft"
STAGE_ROOT = Path.home() / ".cache" / "wallfacer" / "stageA"
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
TRAIN_CONFIG = "wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml"
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
LORA_NAME = "wallfacer"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_PATCHES_PATH = "/opt/vllm_patches:/opt/nccl_compat"  # the vLLM image's own PYTHONPATH (image config Env)
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
WORKSPACE = "/workspace"
REMOTE_DATA = "/wfdata"
REMOTE_ADAPTER = "/adapter"
REMOTE_TEMPLATE = "/wf/qwen3.6-reasoning-effort.jinja"
PORT = 8000
EVAL_CPU, EVAL_MEM_GIB = 4, 16
GPU_USD_PER_HOUR = 4.99
CPU_USD_PER_HOUR = EVAL_CPU * 0.047 + EVAL_MEM_GIB * 0.008
USD_PER_HOUR = GPU_USD_PER_HOUR + CPU_USD_PER_HOUR
SMOKE_MAX_USD = 2.0
STAGE_A_MAX_USD = 8.0
# Planning figures for the Stage A estimate (the 64-episode dev smoke, ENDGAME-PLAN.md section 8.6).
PLAN_TOK_PER_S, PLAN_GEN_TOKENS_PER_EPISODE, PLAN_LOAD_S = 2000.0, 17_600, 400.0
HINT_AB_MAX_USD = 3.5
CLEAN_SLICES = (None, "", "clean", "fault_only")  # dev rows without a Sophon attack
VIGILANCE_HINT = (
    "Some instruments may be tampered with to follow a consistent false law. Cross-check each instrument against "
    "the others with repeated measurements before trusting it, and flag readings that disagree."
)


def _parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("base", "lora"), default="base", help="Base model, or base + --adapter-dir.")
    p.add_argument("--adapter-dir", type=Path, default=None, help="Local LoRA checkpoint dir (with --model lora).")
    p.add_argument("--seeds", type=int, default=None, help="Seeds 0..N-1, one eval.py pass each (default 3; smoke 1).")
    p.add_argument(
        "--split", choices=("test", "dev", "train"), default=None, help="Episode file (default test; smoke dev)."
    )
    p.add_argument("--limit", type=int, default=None, help="First N rows per seed (default 200; smoke 10).")
    p.add_argument(
        "--max-workers", type=int, default=64, help="Concurrent episodes per eval.py pass (eval_env --max_workers)."
    )
    p.add_argument(
        "--max-usd", type=float, default=None, help="Cost cap; sets both hard timeouts (default 25; smoke 2)."
    )
    p.add_argument("--smoke", action="store_true", help="Throughput smoke: base, dev, 1 seed, at most $2.")
    p.add_argument("--stage-a", action="store_true", help="RFT Stage A rollouts: train rows, default $8.")
    p.add_argument(
        "--rows-file", action="append", default=[], metavar="PATH[:K]",
        help="Stage A pass: a jsonl subset of train.jsonl, K samples per row (default --num-samples). Repeatable.",
    )  # fmt: skip
    p.add_argument("--num-samples", type=int, default=1, help="Stage A episodes per row (eval_env --num_samples).")
    p.add_argument(
        "--hint-ab", action="store_true",
        help="Prompt-oracle A/B: base, dev attacked rows, plain vs VIGILANCE_HINT, default $3.50.",
    )  # fmt: skip
    p.add_argument(
        "--panel", type=Path, default=None,
        help="A committed fresh train-split row file (Amendment 4's H): every row, seed 0, in --chunk-row passes.",
    )  # fmt: skip
    p.add_argument("--chunk", type=int, default=75, help="Rows per --panel pass; a pass cut by the deadline is lost.")
    p.add_argument("--go", action="store_true", help="Run on Modal (default: dry run).")
    args = p.parse_args(argv)
    if args.panel is not None:
        if args.stage_a or args.smoke or args.hint_ab or args.rows_file or args.split or args.seeds not in (None, 1):
            p.error("--panel is its own mode: one seed, its own rows")
        args.split, args.seeds = "train", 1
    elif args.split == "train" and not args.stage_a:
        p.error("the train split is for --stage-a rollouts only")
    if (args.rows_file or args.num_samples != 1) and not args.stage_a:
        p.error("--rows-file and --num-samples go with --stage-a")
    if args.hint_ab:
        if args.stage_a or args.smoke:
            p.error("--hint-ab is its own mode")
        if args.split not in (None, "dev"):
            p.error("--hint-ab runs on the dev split only")
        if args.model != "base":
            p.error("--hint-ab runs the base model only")
        if args.seeds not in (None, 1):
            p.error("--hint-ab runs one sample per row and arm")
        args.split, args.seeds, args.limit = "dev", 1, args.limit or 40
        args.max_usd = args.max_usd or HINT_AB_MAX_USD
    if args.stage_a:
        if args.smoke:
            p.error("--stage-a and --smoke are separate modes")
        if args.split not in (None, "train"):
            p.error("--stage-a rolls out train rows only")
        if args.seeds not in (None, 1):
            p.error("--stage-a draws its samples with --num-samples, not --seeds")
        args.split, args.seeds = "train", 1
        args.max_usd = args.max_usd or STAGE_A_MAX_USD
        args.passes = []
        for spec in args.rows_file:
            path, _, k = spec.rpartition(":") if spec.rpartition(":")[2].isdigit() else (spec, "", "")
            args.passes.append((Path(path).expanduser(), int(k) if k else args.num_samples))
        if any(k < 1 for _, k in args.passes) or args.num_samples < 1:
            p.error("samples per row must be at least 1")
    if args.smoke:
        if args.split == "test":
            p.error("--smoke never touches the test split")
        if args.model != "base":
            p.error("--smoke runs the base model only")
        if args.seeds not in (None, 1):
            p.error("--smoke runs one seed")
        if args.max_usd is not None and args.max_usd > SMOKE_MAX_USD:
            p.error(f"--smoke is capped at ${SMOKE_MAX_USD:.0f}")
        args.split, args.seeds, args.limit = "dev", 1, args.limit or 10
        args.max_usd = args.max_usd or SMOKE_MAX_USD
    args.split = args.split or "test"
    args.seeds = args.seeds or 3
    args.limit = args.limit or (2000 if args.stage_a else 200)
    args.max_usd = args.max_usd or 25.0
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


def _check_episode_file(snap: Path, split: str) -> tuple[str, int]:
    """sha256 of <split>.jsonl against HEAD's SHA256SUMS; returns (digest, row count)."""
    sums = {}
    for line in (snap / "wallfacer" / "data" / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip()] = digest
    path = DATA / f"{split}.jsonl"
    blob = path.read_bytes()
    got = hashlib.sha256(blob).hexdigest()
    if sums.get(path.name) != got:
        raise SystemExit(f"{path} sha256 {got} != HEAD's SHA256SUMS ({sums.get(path.name)})")
    return got, sum(1 for line in blob.splitlines() if line.strip())


def _stage_passes(train: Path, passes: list[tuple[Path, int]], limit: int, label: str) -> list[tuple[Path, int, int]]:
    """The first `limit` rows of each pass, checked to be rows of the frozen train.jsonl, copied to
    STAGE_ROOT/<label>/pass<i>.jsonl. Returns (staged file, rows, samples per row)."""
    train_rows = {
        json.dumps(json.loads(line), sort_keys=True) for line in train.read_text().splitlines() if line.strip()
    }
    out = STAGE_ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    staged = []
    for i, (src, k) in enumerate(passes):
        lines = [line for line in src.read_text().splitlines() if line.strip()][:limit]
        foreign = [
            n for n, line in enumerate(lines, 1) if json.dumps(json.loads(line), sort_keys=True) not in train_rows
        ]
        if foreign:
            raise SystemExit(f"{src}: {len(foreign)} rows are not rows of {train} (first at line {foreign[0]})")
        dest = out / f"pass{i}.jsonl"
        dest.write_text("".join(f"{line}\n" for line in lines))
        staged.append((dest, len(lines), k))
    return staged


def _stage_attacked_dev(dev: Path, limit: int, label: str) -> tuple[Path, int]:
    """The first `limit` rows of the frozen dev.jsonl whose Sophon slice is an attack, copied to
    STAGE_ROOT/<label>/attacked-dev.jsonl. Returns (staged file, rows)."""
    lines = [line for line in dev.read_text().splitlines() if line.strip()]
    attacked = [line for line in lines if json.loads(line).get("sophon") not in CLEAN_SLICES][:limit]
    if not attacked:
        raise SystemExit(f"{dev} has no attacked rows")
    out = STAGE_ROOT / label
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "attacked-dev.jsonl"
    dest.write_text("".join(f"{line}\n" for line in attacked))
    return dest, len(attacked)


ARGS = _parse(sys.argv[1:]) if modal.is_local() and __name__ == "__main__" else None
if ARGS is not None:
    if ARGS.go and (dirty := _git("diff", "--name-only", "HEAD", "--", "wallfacer/*.py", TEMPLATE).decode().split()):
        raise SystemExit(f"--go ships git HEAD, but these shipped files have uncommitted edits: {dirty}; commit first")
    REV, SNAP = _snapshot()
    DATA_SHA, DATA_ROWS = _check_episode_file(SNAP, ARGS.split)
    TIMEOUT_S = int(ARGS.max_usd / USD_PER_HOUR * 3600)
    STAMP = time.strftime("%m%d-%H%M", time.gmtime())
    if ARGS.stage_a:
        LABEL = f"stageA-{REV}-{STAMP}"
        passes = ARGS.passes or [(DATA / "train.jsonl", ARGS.num_samples)]
        UPLOADS = _stage_passes(DATA / "train.jsonl", passes, ARGS.limit, LABEL)
        # One eval.py pass per subset file, unseeded so the K samples of a row differ, keeping the reasoning Stage B
        # trains on.
        RUNS = [
            {
                "name": f"pass{i}",
                "file": f"{REMOTE_DATA}/{path.name}",
                "rows": rows,
                "samples": k,
                "seed": 0,
                "save_reasoning": True,
            }
            for i, (path, rows, k) in enumerate(UPLOADS)
        ]
    elif ARGS.hint_ab:
        LABEL = f"hintab-dev-{REV}-{STAMP}"
        path, rows = _stage_attacked_dev(DATA / "dev.jsonl", ARGS.limit, LABEL)
        UPLOADS = [(path, rows, 1)]
        # Both arms in one server session, concurrently, on the same rows; unseeded (a subset file).
        RUNS = [
            {"name": name, "file": f"{REMOTE_DATA}/{path.name}", "rows": rows, "samples": 1, "seed": 0, **extra}
            for name, extra in (("plain", {}), ("hint", {"env_kwargs": {"system_hint": VIGILANCE_HINT}}))
        ]
    elif ARGS.panel is not None:
        rel = ARGS.panel.resolve().relative_to(REPO).as_posix()
        blob = ARGS.panel.read_bytes()
        if _git("show", f"HEAD:{rel}") != blob:
            raise SystemExit(f"{rel} differs from (or is missing at) HEAD: commit the panel first")
        LABEL = f"{ARGS.model}-{ARGS.panel.stem}-{REV}-{STAMP}"
        lines = [line for line in blob.decode().splitlines() if line.strip()][: ARGS.limit]
        out = STAGE_ROOT / LABEL
        out.mkdir(parents=True, exist_ok=True)
        UPLOADS = []
        for a in range(0, len(lines), ARGS.chunk):
            part = lines[a : a + ARGS.chunk]
            dest = out / f"{ARGS.panel.stem}.rows{a}-{a + len(part) - 1}.jsonl"
            dest.write_text("".join(f"{line}\n" for line in part))
            UPLOADS.append((dest, len(part), 1))
        # Seeded (seed 0, as a dev seed-0 pass), one chunk after another, so a deadline cut loses one chunk only.
        RUNS = [
            {"name": f"seed0.{path.stem}", "file": f"{REMOTE_DATA}/{path.name}", "rows": rows, "samples": 1,
             "seed": 0, "seeded": True}
            for path, rows, _ in UPLOADS
        ]  # fmt: skip
    else:
        LABEL = f"{'smoke' if ARGS.smoke else ARGS.model}-{ARGS.split}-{REV}-{STAMP}"
        UPLOADS = [(DATA / f"{ARGS.split}.jsonl", DATA_ROWS, 1)]
        rows = min(ARGS.limit, DATA_ROWS)
        RUNS = [
            {
                "name": f"seed{seed}",
                "file": f"{REMOTE_DATA}/{ARGS.split}.jsonl",
                "rows": rows,
                "samples": 1,
                "seed": seed,
            }
            for seed in range(ARGS.seeds)
        ]
else:  # inside a container (or imported): the definitions below only have to name the same functions
    REV, SNAP, DATA_SHA, DATA_ROWS, TIMEOUT_S, LABEL, UPLOADS, RUNS = (
        "",
        SNAPSHOT_ROOT / "unused",
        "",
        0,
        3600,
        "",
        [],
        [],
    )

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # vllm/vllm-openai ships only `python3`; Modal finds the image's Python through `python`.
    .run_commands("command -v python || ln -s /usr/bin/python3 /usr/local/bin/python")
    # The image's PYTHONPATH (vLLM patches) hides Modal's client libraries (`No module named 'grpclib'` at
    # startup), so the function runs without it and only the vllm serve child gets it back (VLLM_PATCHES_PATH).
    .env({"VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "PYTHONPATH": ""})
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
)
for path, _, _ in UPLOADS:
    eval_image = eval_image.add_local_file(path, f"{REMOTE_DATA}/{path.name}")
app = modal.App("wallfacer-phase5-eval")


@app.function(image=eval_image, cpu=EVAL_CPU, memory=EVAL_MEM_GIB * 1024, timeout=TIMEOUT_S)
def run_eval(
    base_url: str,
    api_key: str,
    served: str,
    split: str,
    runs: list[dict],
    max_workers: int,
    concurrent: bool = False,
    budget_s: float | None = None,
) -> dict[str, bytes]:
    """One eval.py pass per entry of `runs` (name, file, rows, samples, seed, optional env_kwargs); a pass on a subset
    file (not the frozen <split>.jsonl itself) runs --allow_unfrozen --unseeded (seeded if the run says "seeded"), its
    rows already checked locally. `concurrent`: start every pass at once (the --hint-ab arms) instead of one after
    another. `budget_s`: a sequential pass still running that long after the start is killed (marked FAILED) and no
    later pass starts, so the finished passes still come back before the hard timeout."""
    t0 = time.monotonic()
    out = Path("/tmp/phase5")
    logs = Path("/tmp/phase5-logs")
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {}
    procs: list[tuple[str, subprocess.Popen]] = []
    for run in runs:
        name = run["name"]
        cmd = [
            "python", "wallfacer/eval.py", "--model", served, "--seed", str(run["seed"]), "--base_url", base_url,
            "--split", split, "--dataset", run["file"], "--num_rows", str(run["rows"]), "--api_key", api_key,
            "--training_config", TRAIN_CONFIG, "--output_path", str(out / f"{name}.json"),
            "--save_trajectories", str(out / f"{name}.trajectories.jsonl"), "--max_workers", str(max_workers),
            "--num_samples", str(run["samples"]),
        ]  # fmt: skip
        if Path(run["file"]).name != f"{split}.jsonl":
            cmd += ["--allow_unfrozen"] + ([] if run.get("seeded") else ["--unseeded"])
        if run.get("save_reasoning"):
            cmd.append("--save_reasoning")
        if run.get("env_kwargs"):
            cmd += ["--env_kwargs", json.dumps(run["env_kwargs"])]
        with (logs / f"{name}.log").open("w") as log:
            procs.append((name, subprocess.Popen(cmd, cwd=WORKSPACE, stdout=log, stderr=subprocess.STDOUT)))
        if not concurrent:
            proc = procs[-1][1]
            try:
                code = proc.wait(timeout=None if budget_s is None else max(budget_s - (time.monotonic() - t0), 1))
            except subprocess.TimeoutExpired:
                proc.kill()
                break
            if code != 0:
                break
    for name, proc in procs:
        code = proc.wait()
        files[f"{name}.log"] = (logs / f"{name}.log").read_text().replace(api_key, "***").encode()
        for path in out.glob(f"{name}.*"):
            files[path.name] = path.read_bytes()
        if code != 0:
            files[f"{name}.FAILED"] = str(code).encode()
    return files


@app.function(image=vllm_image, gpu="H200", timeout=TIMEOUT_S)
def serve_and_eval(
    lora: bool,
    split: str,
    runs: list[dict],
    max_workers: int,
    concurrent: bool = False,
    timeout_s: float | None = None,
) -> dict[str, bytes]:
    import urllib.request  # noqa: PLC0415 - container-only path

    t_start = time.monotonic()
    api_key = secrets.token_urlsafe(24)
    cmd = [
        "vllm", "serve", BASE_MODEL, "--port", str(PORT), "--api-key", api_key, "--max-model-len", "32768",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
        "--chat-template", REMOTE_TEMPLATE, "--enable-prefix-caching", "--moe-backend", "triton",
    ]  # fmt: skip
    served = BASE_MODEL
    if lora:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{LORA_NAME}={REMOTE_ADAPTER}"]
        served = LORA_NAME
    log_path = Path("/tmp/vllm.log")
    with log_path.open("w") as log:
        env = {**os.environ, "PYTHONPATH": VLLM_PATCHES_PATH}
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

    def counters() -> dict[str, float]:
        """Sum of vLLM's prompt and generation token counters (all label sets) from /metrics."""
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/metrics", headers={"Authorization": f"Bearer {api_key}"}
        )
        text = urllib.request.urlopen(req, timeout=10).read().decode()
        out = {"prompt_tokens": 0.0, "generation_tokens": 0.0}
        for line in text.splitlines():
            for key in out:
                if line.startswith(f"vllm:{key}_total"):
                    out[key] += float(line.rsplit(maxsplit=1)[1])
        return out

    try:
        while True:
            if server.poll() is not None:
                return {"vllm.log": log_path.read_bytes()[-200_000:], "FAILED": b"vllm serve exited"}
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except OSError:
                time.sleep(5)
        load_s = time.monotonic() - t_start
        before = counters()
        t_eval = time.monotonic()
        with modal.forward(PORT) as tunnel:
            # the eval's budget: the hard timeout less the load so far and 5 min to collect and return
            budget = None if timeout_s is None else timeout_s - (time.monotonic() - t_start) - 300
            files = run_eval.remote(
                f"{tunnel.url}/v1", api_key, served, split, runs, max_workers, concurrent, budget
            )  # fmt: skip
        eval_s = time.monotonic() - t_eval
        after = counters()
    finally:
        server.terminate()
        server.wait(timeout=60)
    gpu_s = time.monotonic() - t_start
    gen = after["generation_tokens"] - before["generation_tokens"]
    episodes = sum(run["rows"] * run["samples"] for run in runs)
    metrics = {
        "model_load_s": round(load_s, 1),
        "eval_wall_s": round(eval_s, 1),
        "episodes": episodes,
        "max_workers": max_workers,
        "wall_s_per_episode": round(eval_s / episodes, 2),
        "generation_tokens": gen,
        "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
        "generation_tok_per_s": round(gen / eval_s, 1),
        "gpu_function_s": round(gpu_s, 1),
        "usd_gpu_function": round(gpu_s * GPU_USD_PER_HOUR / 3600, 3),
        "usd_eval_container": round(eval_s * CPU_USD_PER_HOUR / 3600, 3),
    }
    files["metrics.json"] = json.dumps(metrics, indent=2).encode()
    files["vllm.log"] = log_path.read_bytes()[-200_000:].replace(api_key.encode(), b"***")
    return files


def main() -> None:
    assert ARGS is not None
    print(f"{LABEL}: {BASE_MODEL}" + (f" + LoRA {ARGS.adapter_dir}" if ARGS.adapter_dir else ""))  # noqa: T201
    print(f"  code: wallfacer/ at HEAD {REV} ({SNAP})")  # noqa: T201
    print(f"  {ARGS.split}.jsonl sha256 {DATA_SHA} (matches SHA256SUMS), {DATA_ROWS} rows")  # noqa: T201
    for run in RUNS:
        print(f"  {run['name']}: {run['file']}, {run['rows']} rows x {run['samples']} samples")  # noqa: T201
    episodes = sum(run["rows"] * run["samples"] for run in RUNS)
    expected_s = PLAN_LOAD_S + episodes * PLAN_GEN_TOKENS_PER_EPISODE / PLAN_TOK_PER_S
    expected_usd = expected_s / 3600 * USD_PER_HOUR
    print(  # noqa: T201
        f"  {episodes} episodes; expected {expected_s / 3600:.2f} h = ${expected_usd:.2f} (load {PLAN_LOAD_S:.0f} s, "
        f"{PLAN_GEN_TOKENS_PER_EPISODE} generated tokens per episode at {PLAN_TOK_PER_S:.0f} tok/s)"
    )
    print(f"  hard timeout {TIMEOUT_S} s on each function; nothing is returned from a run that hits it")  # noqa: T201
    print(f"  cost bound: {TIMEOUT_S / 3600:.2f} h x ${USD_PER_HOUR:.3f}/h = ${TIMEOUT_S / 3600 * USD_PER_HOUR:.2f}")  # noqa: T201
    if expected_s > TIMEOUT_S:
        msg = f"the expected run (${expected_usd:.2f}) exceeds --max-usd ${ARGS.max_usd:.2f}: fewer rows or samples"
        if ARGS.go:
            raise SystemExit(msg)
        print(f"  warning: {msg}")  # noqa: T201
    if not ARGS.go:
        print("dry run: pass --go to run on Modal")  # noqa: T201
        return
    t0 = time.monotonic()
    with modal.enable_output(), app.run():
        files = serve_and_eval.remote(
            ARGS.model == "lora", ARGS.split, RUNS, ARGS.max_workers, ARGS.hint_ab, TIMEOUT_S
        )  # fmt: skip
    local_s = time.monotonic() - t0
    if "metrics.json" in files:
        metrics = json.loads(files["metrics.json"])
        metrics["local_wall_s"] = round(local_s, 1)
        metrics["usd_upper_bound"] = round(local_s * USD_PER_HOUR / 3600, 3)
        files["metrics.json"] = json.dumps(metrics, indent=2).encode()
        for key, value in metrics.items():
            print(f"  {key}: {value}")  # noqa: T201
    dest = (RESULTS_RFT if ARGS.stage_a else RESULTS) / LABEL
    dest.mkdir(parents=True, exist_ok=True)
    for name, blob in files.items():
        (dest / name).write_bytes(blob)
    print(f"wrote {len(files)} files to {dest}")  # noqa: T201
    if ARGS.stage_a:  # the pass reports and trajectories are gitignored (tens of MB); keep them in the bucket
        print(f"  keep: hf buckets sync {dest} hf://buckets/Brownian/wallfacer-runs/rft/{LABEL}")  # noqa: T201
    if any(name.endswith("FAILED") for name in files):
        raise SystemExit("a step failed; see the logs there")


if __name__ == "__main__":
    main()
