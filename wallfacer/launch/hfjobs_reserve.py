"""The test chain's reserve panel and the Brev run's unretried rows on Hugging Face Jobs (PREREGISTRATION 15.13).
Two h200 jobs in one network group, billed to Von-Neumann: `serve` runs Halo's vLLM image and `client` Halo's hopper
image, both at the digests the Brev VM ran (hfjobs_routec.VLLM_IMAGE, HALO_IMAGE); the in-job half is
hfjobs_reserve_remote.sh. A dry run by default.

    P=~/.cache/wallfacer/hf-latest-venv/bin/python
    $P wallfacer/launch/hfjobs_reserve.py launch --workdir ~/.cache/wallfacer/testchain/run1 --max-usd 12 [--go]
    $P wallfacer/launch/hfjobs_reserve.py pull LABEL     # outputs to wallfacer/results/test-chain/LABEL

launch reads a finished tc_prepare.py/tc_drive.sh workdir: the 4 reserve jobs (their chunks checked against the first
100 rows of reserve/test_reserve.jsonl and SHA256SUMS), and for every other chunk the rows with no error-free episode
in the Brev outputs (out/<dir>/<job>[.retryK].trajectories.jsonl). Those become `<job>.hfretry1` jobs with the same
rows, model and seed; tries are counted per row across Brev and HF, at most 3 retries in all (allow.tsv). It reads only
the error flag and the prompt of each episode, never a score. The client runs the Brev run's own code (its repo.tar).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import string
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from wallfacer.launch import hfjobs_routec as hf  # noqa: E402

SCRIPTS = Path("~/.cache/wallfacer/scripts").expanduser()
sys.path.insert(0, str(SCRIPTS))
import tc_retry  # noqa: E402  (errored, prompt, episodes: error flag and prompt only)

ADAPTER = Path("~/.cache/wallfacer/rft-sft/wgrpo-f678a15eb057-1204-2017/adapter").expanduser()  # WF-1 @ e2f6f0fe
ADAPTER_SHA256 = "d81aae48c57287e70b3f32eac9fd0335a4c8238f11861a57154ecb0b8659f1f2"
RESERVE = Path("~/.cache/wallfacer/data/reserve/test_reserve.jsonl").expanduser()
REMOTE = Path(__file__).resolve().parent / "hfjobs_reserve_remote.sh"
RESULTS = REPO / "wallfacer/results/test-chain"
MAX_RETRIES = 3
SLOTS = 3  # 3 x 50 workers: 150 episodes in flight, as registered and as on Brev
BOOTSTRAP = (
    "import os, sys; from huggingface_hub import snapshot_download; "
    "pre = os.environ['WF_PREFIX'] + '/inputs'; "
    "d = snapshot_download(os.environ['WF_REPO'], repo_type='dataset', revision=os.environ['WF_INPUTS_REV'], "
    "allow_patterns=[pre + '/*'], local_dir='/wfin'); "
    "os.execvp('bash', ['bash', f'/wfin/{pre}/hfjobs_reserve_remote.sh', sys.argv[1], f'/wfin/{pre}'])"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jobs(path: Path) -> list[list[str]]:
    return [x.split("\t") for x in path.read_text().splitlines() if x.strip()]


def reserve_jobs(workdir: Path) -> list[list[str]]:
    res = [j for j in jobs(workdir / "jobs.tsv") if j[6].endswith("-reserve")]
    files = sorted({j[3] for j in res})
    if len(res) != 4 or len(files) != 2:
        raise SystemExit(f"{workdir}/jobs.tsv: {len(res)} reserve jobs over {len(files)} chunks, expected 4 over 2")
    sums = dict(x.split()[::-1] for x in (REPO / "wallfacer/data/SHA256SUMS").read_text().splitlines() if x)
    if sums.get("reserve/test_reserve.jsonl") != sha256(RESERVE.read_bytes()):
        raise SystemExit("reserve/test_reserve.jsonl does not match wallfacer/data/SHA256SUMS")
    first = "".join(x + "\n" for x in RESERVE.read_text().splitlines()[:100])
    if "".join((workdir / "data" / f).read_text() for f in files) != first:
        raise SystemExit("the reserve chunks are not the first 100 rows of reserve/test_reserve.jsonl")
    return res

def leftovers(workdir: Path, panels: set[str]) -> tuple[list[list[str]], list[list[str]], dict[str, bytes], list[str]]:
    """Per Brev chunk of `panels`, the rows with no error-free episode: jobs, allow.tsv lines, data files, report."""
    out_jobs, allow, data, report = [], [], {}, []
    for name, model, split, file, _rows, seed, d in jobs(workdir / "jobs.tsv"):
        if d.split("-", 1)[1] not in panels:
            continue
        eps = [e for p in sorted((workdir / "out" / d).glob(f"{name}*.trajectories.jsonl"))
               for e in tc_retry.episodes(p)]  # fmt: skip
        tries = Counter(tc_retry.prompt(e) for e in eps)
        fine = {tc_retry.prompt(e) for e in eps if not tc_retry.errored(e)}
        rows = [x for x in (workdir / "data" / file).read_text().splitlines() if x.strip()]
        left: dict[int, list[str]] = {}
        unrun = 0
        for row in rows:
            p = str(json.loads(row).get("prompt"))
            if p in fine:
                continue
            if tries[p] == 0:
                unrun += 1
                continue
            n_left = MAX_RETRIES - (tries[p] - 1)
            if n_left <= 0:
                report.append(f"{d}/{name}: a row used all {MAX_RETRIES} retries on Brev; stays a failure")
                continue
            left.setdefault(n_left, []).append(row)
        if unrun:
            report.append(f"{d}/{name}: {unrun} rows never ran on Brev (not a retry; not shipped)")
        for i, (n_left, rs) in enumerate(sorted(left.items())):
            job = f"{name}.hfretry1{string.ascii_lowercase[i] if i else ''}"
            f = f"{d}.{job}.jsonl"
            data[f] = "".join(r + "\n" for r in rs).encode()
            out_jobs.append([job, model, split, f, str(len(rs)), seed, d])
            allow.append([d, job, str(n_left)])
            report.append(f"{d}/{job}: {len(rs)} rows, {n_left} HF tries at most")
    return out_jobs, allow, data, report


def plan(args: argparse.Namespace) -> hf.Plan:
    workdir = Path(args.workdir).expanduser().resolve()
    if not (workdir / "STOPPED").is_file():
        raise SystemExit(f"{workdir}: the Brev run has not stopped yet")
    if sha256((ADAPTER / "adapter_model.safetensors").read_bytes()) != ADAPTER_SHA256:
        raise SystemExit("adapter_model.safetensors is not WF-1 @ e2f6f0fe")
    res = reserve_jobs(workdir)
    extra, allow, data, report = leftovers(workdir, set(args.panels.split(",")))
    rev = hf._git("rev-parse", "--short=12", "HEAD").strip()
    label = f"reserve-hf-{rev}-{time.strftime('%m%d-%H%M', time.gmtime())}"
    tsv = "".join("\t".join(j) + "\n" for j in res + extra).encode()
    inputs: dict[str, Path | bytes] = {
        "hfjobs_reserve_remote.sh": REMOTE,
        "repo.tar": workdir / "repo.tar",
        "adapter/adapter_config.json": ADAPTER / "adapter_config.json",
        "adapter/adapter_model.safetensors": ADAPTER / "adapter_model.safetensors",
        "s/jobs.tsv": tsv,
        "s/allow.tsv": "".join("\t".join(a) + "\n" for a in allow).encode(),
        "s/tc_retry.py": SCRIPTS / "tc_retry.py",
        **{f"s/data/{f}": workdir / "data" / f for f in sorted({j[3] for j in res})},
        **{f"s/data/{f}": b for f, b in data.items()},
    }
    timeout_s = hf.timeout_for(args.max_usd, [hf.GPU_FLAVOR, hf.GPU_FLAVOR])
    cmd = lambda role: ("python3", "-c", BOOTSTRAP, role)  # noqa: E731
    server = hf.JobSpec(
        "serve", hf.VLLM_IMAGE, hf.GPU_FLAVOR, timeout_s,
        hf._env(label, hf.deadline_for(timeout_s, hf.VLLM_IMAGE), hf.VLLM_IMAGE),
        labels=hf._labels(label, "reserve", rev, "serve"), network_group=label, network_alias="vllm", command=cmd("serve"),
    )  # fmt: skip
    client = hf.JobSpec(
        "eval-client", hf.HALO_IMAGE, hf.GPU_FLAVOR, timeout_s,  # hf.go cancels the server unless "eval-client" starts
        hf._env(label, hf.deadline_for(timeout_s, hf.HALO_IMAGE), hf.HALO_IMAGE,
                {"WF_SERVER_JOB": hf.SERVER_JOB_PLACEHOLDER, "SLOTS": str(SLOTS)}),
        labels=hf._labels(label, "reserve", rev, "client"), network_group=label, network_alias="client",
        command=cmd("client"),
    )  # fmt: skip
    episodes = sum(int(j[4]) for j in res + extra)
    # server pull + load about 8 min; 150 in flight at about 490 episodes/h (Brev, Dec 10); retries about 15 min
    expected_s = hf.PULL_ALLOWANCE_S[hf.VLLM_IMAGE] + 470 + episodes / 490 * 3600 + 900
    lines = [
        f"serve: {hf.VLLM_IMAGE} (Brev's), tc_vm.sh's serve line, WF-1 {ADAPTER_SHA256[:12]} under its Hub id",
        f"client: {hf.HALO_IMAGE} (Brev's), the Brev run's code ({workdir / 'repo.tar'}), {SLOTS} jobs x 50 workers",
        f"reserve: {len(res)} jobs, {sum(int(j[4]) for j in res)} episodes, then up to {MAX_RETRIES} retry rounds",
        f"Brev leftovers ({args.panels}): {len(extra)} .hfretry jobs, {sum(int(j[4]) for j in extra)} episodes",
        *[f"  {x}" for x in report],
    ]
    local = {"workdir": str(workdir), "slots": SLOTS, "max_usd": args.max_usd}
    return hf.Plan("reserve", label, rev, inputs, [server, client], expected_s, lines, local)


def launch(args: argparse.Namespace) -> None:
    the_plan = plan(args)
    if args.go and hf._git("status", "--porcelain", "--untracked-files=no", "--", "wallfacer/launch").strip():
        raise SystemExit("--go ships wallfacer/launch at HEAD; commit it first")
    hf.print_plan(the_plan, args.max_usd, args.go)
    if args.go:
        hf.go(the_plan, detach=True)
    else:
        hf.dry_run(the_plan)


def pull(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    dest = RESULTS / args.label
    pre = f"runs/{args.label}/outputs"
    got = snapshot_download(hf.RUNS_REPO, repo_type="dataset", allow_patterns=[pre + "/*"], token=hf.read_token(),
                            local_dir=str(hf.JOBS_ROOT / args.label))  # fmt: skip
    subprocess.run(["rsync", "-a", f"{got}/{pre}/", f"{dest}/"], check=True)
    print(dest)  # noqa: T201


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--workdir", required=True, help="The Brev run's tc_drive.sh workdir (stopped).")
    la.add_argument("--max-usd", type=float, required=True, help="Cost cap for both jobs together ($10/h).")
    la.add_argument("--panels", default="t2,flicker", help="Panels whose unretried Brev rows go along (15.13: T2, F).")
    la.add_argument("--go", action="store_true", help="Upload the inputs and submit (bills Von-Neumann).")
    pu = sub.add_parser("pull")
    pu.add_argument("label")
    args = p.parse_args()
    {"launch": launch, "pull": pull}[args.cmd](args)


if __name__ == "__main__":
    main()
