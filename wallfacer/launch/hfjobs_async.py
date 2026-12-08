"""WF-Async on ONE Hugging Face Jobs h200x2 node: vLLM on GPU 1, Halo trainer on GPU 0, weight sync over localhost
(the in-job half is hfjobs_async_remote.sh). A dry run by default: prints the plan and the exact `hf jobs run` line.

    P=~/.cache/wallfacer/hf-latest-venv/bin/python
    $P wallfacer/launch/hfjobs_async.py launch --rows R.jsonl --max-usd 15 [--max-steps 48] [--resume LABEL] [--go]
    $P wallfacer/launch/hfjobs_async.py pull LABEL          # outputs to wallfacer/results/win/async-hf/LABEL
    $P wallfacer/launch/brev/async_verdict.py wallfacer/results/win/async-hf/LABEL/metrics.jsonl --usd-per-hour 10

launch: stages the inputs to hf://buckets/Brownian/wallfacer-runs/runs/<label>/inputs (git archive HEAD of the code,
dev.jsonl checked against SHA256SUMS, the train-split rows file, the WF-1 adapter) and submits one h200x2 job with
--timeout = max_usd / $10/h. The trainer stops WRAPUP_S before the timeout so the last upload lands; the job uploads
metrics, logs and the newest full checkpoint every 5 min. --resume LABEL starts from that slice's uploaded checkpoint.
Uses HF_TOKEN (Brownian: Jobs and the bucket). --go refuses uncommitted code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUCKET = "hf://buckets/Brownian/wallfacer-runs/runs"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
FLAVOR, USD_PER_HOUR = "h200x2", 10.0
WRAPUP_S = 600  # trainer stop -> final upload, before the job timeout
ADAPTER = Path("~/.cache/wallfacer/async/wf1-adapter").expanduser()  # WF-1, Von-Neumann/...-w3-episode-grpo-kimi
DEV = Path("~/.cache/wallfacer/data/dev.jsonl").expanduser()
HF = str(Path("~/.cache/wallfacer/hf-latest-venv/bin/hf").expanduser())
RESULTS = REPO / "wallfacer/results/win/async-hf"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def check_rows(rows: Path) -> int:
    lines = [json.loads(x) for x in rows.read_text().splitlines() if x.strip()]
    if bad := [r.get("split") for r in lines if r.get("split") != "train"]:
        raise SystemExit(f"{rows}: {len(bad)} rows not in the train split")
    return len(lines)


def check_dev() -> None:
    sums = dict(line.split()[::-1] for line in (REPO / "wallfacer/data/SHA256SUMS").read_text().splitlines() if line)
    if sums.get("dev.jsonl") != sha256(DEV):
        raise SystemExit("dev.jsonl does not match wallfacer/data/SHA256SUMS")


def launch(args: argparse.Namespace) -> None:
    rows = Path(args.rows).resolve()
    n = check_rows(rows)
    check_dev()
    rev = git("rev-parse", "--short=12", "HEAD")
    if args.go and git(
        "status", "--porcelain", "--", "wallfacer/*.py", "wallfacer/launch", "wallfacer/configs", "halo"
    ):
        raise SystemExit("--go ships git HEAD; commit the code first")
    label = f"wfasync-hf-{rev}-{time.strftime('%m%d-%H%M', time.gmtime())}"
    timeout_s = int(args.max_usd / USD_PER_HOUR * 3600)
    dest = f"{BUCKET}/{label}"
    env = {
        "WF_LABEL": label, "WF_BUCKET": dest, "WF_TRAIN_SHA256": sha256(rows), "WF_SYNC_S": "300",
        "WF_TRAIN_ARGS": f"--max_steps={args.max_steps}",
    }  # fmt: skip
    if args.resume:
        env["WF_RESUME"] = f"{BUCKET}/{args.resume}/out/ckpt"
    if args.setup_only:
        env["WF_SETUP_ONLY"] = "1"
    print(f"label {label}: {n} rows {rows.name} ({env['WF_TRAIN_SHA256'][:16]}), code {rev}")  # noqa: T201
    print(f"  {FLAVOR} ${USD_PER_HOUR:.2f}/h, --timeout {timeout_s} s -> cost bound ${args.max_usd:.2f}")  # noqa: T201
    print(f"  outputs {dest}/out (every {env['WF_SYNC_S']} s)")  # noqa: T201
    if not args.go:
        print("  dry run; the job line follows with WF_STOP_AT computed at submit time")  # noqa: T201
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "data").mkdir()
        (stage / "adapter").mkdir()
        subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", "-o", str(stage / "code.tar"), "HEAD",
                        "halo", "scripts", "jinja-templates", "wallfacer", "docker", "uv.lock", ":!wallfacer/results"],
                       check=True)  # fmt: skip
        shutil.copy(DEV, stage / "data/dev.jsonl")
        shutil.copy(rows, stage / "data/rows.jsonl")
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(ADAPTER / f, stage / "adapter" / f)
        if args.go:
            subprocess.run([HF, "buckets", "sync", str(stage), f"{dest}/inputs", "--quiet"], check=True)
    remote = (REPO / "wallfacer/launch/hfjobs_async_remote.sh").read_text()
    env["WF_STOP_AT"] = str(int(time.time()) + timeout_s - WRAPUP_S)
    # Billed to Von-Neumann (its token submits); HF_TOKEN (Brownian) goes in as the job's secret for the bucket.
    cmd = [HF, "jobs", "run", "--flavor", FLAVOR, "--timeout", f"{timeout_s}s", "--detach", "--name", label,
           "--namespace", "Von-Neumann", "--secrets", "HF_TOKEN"]  # fmt: skip
    for k, v in env.items():
        cmd += ["--env", f"{k}={v}"]
    cmd += [IMAGE, "bash", "-c", remote]
    shown = [c if c is not remote else '"$(cat wallfacer/launch/hfjobs_async_remote.sh)"' for c in cmd]
    print("  " + " ".join(shown))  # noqa: T201
    if not args.go:
        return
    vn = Path("~/.cache/wallfacer/secrets/hf-von-neumann.token").expanduser().read_text().strip()
    proc = subprocess.run([*cmd[:3], "--token", vn, *cmd[3:]], capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(f"hf jobs run failed: {proc.stderr.strip()[-800:]}")
    out = proc.stdout.strip()
    RESULTS.joinpath(label).mkdir(parents=True, exist_ok=True)
    (RESULTS / label / "launch.json").write_text(
        json.dumps({"job": out.splitlines()[-1] if out else "", **env, "max_usd": args.max_usd,
                    "timeout_s": timeout_s, "flavor": FLAVOR, "image": IMAGE, "rows": str(rows)}, indent=1) + "\n"
    )  # fmt: skip
    print(f"submitted: {out}")  # noqa: T201


def pull(args: argparse.Namespace) -> None:
    dest = RESULTS / args.label
    dest.mkdir(parents=True, exist_ok=True)
    excl = [] if args.ckpt else ["--exclude", "ckpt/*"]
    subprocess.run([HF, "buckets", "sync", f"{BUCKET}/{args.label}/out", str(dest), "--quiet", *excl], check=True)
    print(dest)  # noqa: T201


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--rows", required=True, help="Fresh train-split rows (Amendment 4 WF-Async stream).")
    la.add_argument("--max-usd", type=float, required=True, help="Cost cap: the job's --timeout at $10/h.")
    la.add_argument("--max-steps", type=int, default=48)
    la.add_argument("--resume", default=None, help="A previous slice's label: resume from its uploaded checkpoint.")
    la.add_argument("--setup-only", action="store_true", help="Stop once the vLLM server is healthy.")
    la.add_argument("--go", action="store_true", help="Upload the inputs and submit (bills).")
    pu = sub.add_parser("pull")
    pu.add_argument("label")
    pu.add_argument("--ckpt", action="store_true", help="Also download the checkpoint.")
    args = p.parse_args()
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN (Brownian) is not set")
    {"launch": launch, "pull": pull}[args.cmd](args)


if __name__ == "__main__":
    main()
