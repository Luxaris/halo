"""The test chain's reserve panel (PREREGISTRATION 15.12: 100 rows, seed 0, base and WF-1) on ONE Hugging Face Jobs
h200 (the in-job half is hfjobs_reserve_remote.sh). A dry run by default: prints the plan and the `hf jobs run` line.

    P=~/.cache/wallfacer/hf-latest-venv/bin/python
    $P wallfacer/launch/hfjobs_reserve.py launch --workdir ~/.cache/wallfacer/testchain/run1 --max-usd 6 [--go]
    $P wallfacer/launch/hfjobs_reserve.py pull LABEL     # outputs to wallfacer/results/test-chain/LABEL

launch: takes the reserve jobs and chunk files from a tc_prepare.py workdir, checks that the chunks are the first 100
rows of reserve/test_reserve.jsonl and that file against wallfacer/data/SHA256SUMS, checks the WF-1 adapter, stages
the inputs to hf://buckets/Brownian/wallfacer-runs/runs/<label>/inputs and submits one h200 job (Von-Neumann) with
--timeout = max_usd / $5/h. Uses HF_TOKEN (Brownian: the bucket). Prints no score. --go refuses uncommitted code.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUCKET = "hf://buckets/Brownian/wallfacer-runs/runs"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # the Brev test chain's eval client image
FLAVOR, USD_PER_HOUR = "h200", 5.0
ADAPTER = Path("~/.cache/wallfacer/rft-sft/wgrpo-f678a15eb057-1204-2017/adapter").expanduser()  # WF-1 @ e2f6f0fe
ADAPTER_SHA256 = "d81aae48c57287e70b3f32eac9fd0335a4c8238f11861a57154ecb0b8659f1f2"
RETRY = Path("~/.cache/wallfacer/scripts/tc_retry.py").expanduser()
HF = str(Path("~/.cache/wallfacer/hf-latest-venv/bin/hf").expanduser())
RESULTS = REPO / "wallfacer/results/test-chain"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def reserve_jobs(workdir: Path) -> list[str]:
    jobs = [x for x in (workdir / "jobs.tsv").read_text().splitlines() if x.endswith("-reserve")]
    if len(jobs) != 4:
        raise SystemExit(f"{workdir}/jobs.tsv: {len(jobs)} reserve jobs, expected 4")
    files = sorted({x.split("\t")[3] for x in jobs})
    chunks = "".join((workdir / "data" / f).read_text() for f in files)
    src = Path("~/.cache/wallfacer/data/reserve/test_reserve.jsonl").expanduser()  # the rows are not in git
    sums = dict(line.split()[::-1] for line in (REPO / "wallfacer/data/SHA256SUMS").read_text().splitlines() if line)
    if sums.get("reserve/test_reserve.jsonl") != sha256(src):
        raise SystemExit("reserve/test_reserve.jsonl does not match wallfacer/data/SHA256SUMS")
    first = "".join(x + "\n" for x in src.read_text().splitlines()[:100])
    if chunks != first:
        raise SystemExit("the reserve chunks are not the first 100 rows of reserve/test_reserve.jsonl")
    if sha256(ADAPTER / "adapter_model.safetensors") != ADAPTER_SHA256:
        raise SystemExit("adapter_model.safetensors is not WF-1 @ e2f6f0fe")
    return jobs


def launch(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir).expanduser().resolve()
    jobs = reserve_jobs(workdir)
    rev = git("rev-parse", "--short=12", "HEAD")
    if args.go and git("status", "--porcelain", "--", "wallfacer/*.py", "wallfacer/launch", "wallfacer/configs", "halo"):
        raise SystemExit("--go ships git HEAD; commit the code first")
    label = f"reserve-hf-{rev}-{time.strftime('%m%d-%H%M', time.gmtime())}"
    timeout_s = int(args.max_usd / USD_PER_HOUR * 3600)
    dest = f"{BUCKET}/{label}"
    print(f"label {label}: 4 jobs (2 chunks x base, WF-1), 200 episodes, {args.slots} at a time, code {rev}")  # noqa: T201
    print(f"  {FLAVOR} ${USD_PER_HOUR:.2f}/h, --timeout {timeout_s} s -> cost bound ${args.max_usd:.2f}")  # noqa: T201
    print(f"  outputs {dest}/out (after every job)")  # noqa: T201
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "s/data").mkdir(parents=True)
        (stage / "adapter").mkdir()
        subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", "-o", str(stage / "code.tar"), "HEAD",
                        "halo", "scripts", "jinja-templates", "wallfacer", "docker", "uv.lock", ":!wallfacer/results"],
                       check=True)  # fmt: skip
        (stage / "s/jobs.tsv").write_text("".join(x + "\n" for x in jobs))
        shutil.copy(RETRY, stage / "s/tc_retry.py")
        for f in sorted({x.split("\t")[3] for x in jobs}):
            shutil.copy(workdir / "data" / f, stage / "s/data" / f)
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(ADAPTER / f, stage / "adapter" / f)
        if args.go:
            subprocess.run([HF, "buckets", "sync", str(stage), f"{dest}/inputs", "--quiet"], check=True)
    remote = (REPO / "wallfacer/launch/hfjobs_reserve_remote.sh").read_text()
    env = {"WF_LABEL": label, "WF_BUCKET": dest, "WF_STOP_AT": str(int(time.time()) + timeout_s - 300),
           "SLOTS": str(args.slots)}  # fmt: skip
    # Billed to Von-Neumann (its token submits); HF_TOKEN (Brownian) goes in as the job's secret for the bucket.
    cmd = [HF, "jobs", "run", "--flavor", FLAVOR, "--timeout", f"{timeout_s}s", "--detach", "--name", label,
           "--namespace", "Von-Neumann", "--secrets", "HF_TOKEN"]  # fmt: skip
    for k, v in env.items():
        cmd += ["--env", f"{k}={v}"]
    cmd += [IMAGE, "bash", "-c", remote]
    shown = [c if c is not remote else '"$(cat wallfacer/launch/hfjobs_reserve_remote.sh)"' for c in cmd]
    print("  " + " ".join(shown))  # noqa: T201
    if not args.go:
        print("  dry run: nothing uploaded or submitted")  # noqa: T201
        return
    vn = Path("~/.cache/wallfacer/secrets/hf-von-neumann.token").expanduser().read_text().strip()
    proc = subprocess.run([*cmd[:3], "--token", vn, *cmd[3:]], capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(f"hf jobs run failed: {proc.stderr.strip()[-800:]}")
    print(f"submitted: {proc.stdout.strip()}")  # noqa: T201


def pull(args: argparse.Namespace) -> None:
    dest = RESULTS / args.label
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([HF, "buckets", "sync", f"{BUCKET}/{args.label}/out", str(dest), "--quiet"], check=True)
    print(dest)  # noqa: T201


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--workdir", required=True, help="tc_prepare.py workdir holding the reserve jobs and chunks.")
    la.add_argument("--max-usd", type=float, required=True, help="Cost cap: the job's --timeout at $5/h.")
    la.add_argument("--slots", type=int, default=4, help="Chunks at a time (50 episodes in flight each).")
    la.add_argument("--go", action="store_true", help="Upload the inputs and submit (bills).")
    pu = sub.add_parser("pull")
    pu.add_argument("label")
    args = p.parse_args()
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN (Brownian) is not set")
    {"launch": launch, "pull": pull}[args.cmd](args)


if __name__ == "__main__":
    main()
