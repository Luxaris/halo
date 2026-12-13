"""Clean-room rerun of the judges' commands on Hugging Face Jobs (exploratory; after the registered test chain).

Two h200 jobs in one network group, billed to Von-Neumann, with NO token in either container: `serve` (Halo's vLLM
image) and `client` (Halo's training image) each clone the public repo and run hfjobs_cleanroom_remote.sh, which runs
the serve line of competition/SUBMISSION.md, then finetune.eval_command of competition/submission.yaml for the adapter
and for the base model (one Panel T seed each, timed), then a few optimizer steps of run.command. The script goes in
on the command line, outputs come back only through the job logs. A dry run by default; --go writes the ledger row
(the cost bound) first, then submits; `watch` saves both logs to wallfacer/results/cleanroom/<label>/ and cancels the
server once the client has ended. Never touches LOOKS.md or the registered analysis.

    P=~/.cache/wallfacer/hf-latest-venv/bin/python
    $P wallfacer/launch/hfjobs_cleanroom.py launch --repo-url https://github.com/Luxaris/halo --ref work [--go]
    $P wallfacer/launch/hfjobs_cleanroom.py watch LABEL
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from wallfacer.launch import hfjobs_routec as hf  # noqa: E402

REMOTE = Path(__file__).resolve().parent / "hfjobs_cleanroom_remote.sh"
RESULTS = REPO / "wallfacer/results/cleanroom"
LEDGER = Path("~/.cache/wallfacer/ledger/hf.jsonl").expanduser()
SERVE_MIN, CLIENT_MIN = 120, 130  # hard timeouts: 250 h200-minutes, $20.83 at $5/h


def specs(label: str, repo_url: str, ref: str) -> list[hf.JobSpec]:
    script = REMOTE.read_text()
    out = []
    for role, image, minutes, alias in (("serve", hf.VLLM_IMAGE, SERVE_MIN, "vllm"),
                                        ("client", hf.HALO_IMAGE, CLIENT_MIN, "client")):  # fmt: skip
        env = {"WF_REPO_URL": repo_url, "WF_REF": ref, "WF_DEADLINE_S": str(hf.deadline_for(minutes * 60, image))}
        out.append(hf.JobSpec(role, image, hf.GPU_FLAVOR, minutes * 60, env, secrets=(),
                              labels={"project": "wallfacer", "routec": label, "stage": "cleanroom", "role": role},
                              network_group=label, network_alias=alias, command=("bash", "-c", script, "cleanroom", role)))  # fmt: skip
    return out


def launch(args: argparse.Namespace) -> None:
    label = f"cleanroom-{datetime.now(timezone.utc):%m%d-%H%M}"
    jobs = specs(label, args.repo_url, args.ref)
    usd = sum(j.timeout_s for j in jobs) / 3600 * hf.FLAVOR_USD_PER_HOUR[hf.GPU_FLAVOR]
    print(f"{label}: {args.repo_url} {args.ref}; serve {SERVE_MIN} min + client {CLIENT_MIN} min of h200, bound ${usd:.2f}")  # noqa: T201
    token = {"HF_TOKEN": hf.read_token()}  # authenticates the hf CLI here only; the jobs get no secret
    if not args.go:
        for j in jobs:
            print(hf._hf_jobs_run(j, ["--dry-run"], token).replace(REMOTE.read_text(), "<hfjobs_cleanroom_remote.sh>"))  # noqa: T201
        print("dry run: nothing submitted; pass --go")  # noqa: T201
        return
    with LEDGER.open("a") as f:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run_id": label, "usd": round(usd, 2),
               "model": "hf-jobs 2x h200 (Von-Neumann) clean-room rerun of the judges' commands, upper bound"}  # fmt: skip
        f.write(json.dumps(row) + "\n")
    refs = {}
    for j in jobs:
        refs[j.role] = hf._job_ref(hf._hf_jobs_run(j, ["--detach", "--format", "json"], token))
        print(f"  job {j.role}: {refs[j.role]}  https://huggingface.co/jobs/{refs[j.role]}")  # noqa: T201
    dest = RESULTS / label
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "jobs.json").write_text(json.dumps({"label": label, "repo_url": args.repo_url, "ref": args.ref,
                                                "jobs": refs, "usd_bound": round(usd, 2)}, indent=2) + "\n")  # fmt: skip
    print(f"then: {sys.executable} {__file__} watch {label}")  # noqa: T201


def watch(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415

    dest = RESULTS / args.label
    refs = json.loads((dest / "jobs.json").read_text())["jobs"]
    api, env = HfApi(token=hf.read_token()), {"HF_TOKEN": hf.read_token()}
    stage = lambda r: api.inspect_job(job_id=r.split("/")[1], namespace=hf.NAMESPACE).status.stage  # noqa: E731
    last = None
    while True:
        st = {role: stage(r) for role, r in refs.items()}
        for role, r in refs.items():
            if st[role] != "SCHEDULING":
                log = subprocess.run([hf.hf_cli(), "jobs", "logs", r], env={**__import__("os").environ, **env},
                                     capture_output=True, text=True).stdout  # fmt: skip
                (dest / f"{role}.log.txt").write_text(log)
        if st != last:
            print(time.strftime("%H:%MZ", time.gmtime()), st, flush=True)  # noqa: T201
            last = st
        if st["client"] not in ("SCHEDULING", "RUNNING"):
            if st["serve"] in ("SCHEDULING", "RUNNING"):
                api.cancel_job(job_id=refs["serve"].split("/")[1], namespace=hf.NAMESPACE)
                print("cancelled the server: the client has ended", flush=True)  # noqa: T201
                continue
            print("END", st, flush=True)  # noqa: T201
            return
        time.sleep(120)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--repo-url", required=True, help="Public repo to clone, e.g. https://github.com/Luxaris/halo")
    la.add_argument("--ref", default="work", help="Branch to clone.")
    la.add_argument("--go", action="store_true", help="Write the ledger row, then submit (bills Von-Neumann).")
    wa = sub.add_parser("watch")
    wa.add_argument("label")
    args = p.parse_args()
    {"launch": launch, "watch": watch}[args.cmd](args)


if __name__ == "__main__":
    main()
