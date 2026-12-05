"""Smoke tests of the judges' path on Hugging Face Jobs: the competition entry's eval_command and run.command, run from
a clean checkout (`git archive HEAD`, halo/ included) in Halo's images with nothing installed.

    python wallfacer/launch/hfjobs_judge_smoke.py eval [--model lora|base] [--fallback] [--max-usd 3.5] [--go]
    python wallfacer/launch/hfjobs_judge_smoke.py train [--max-usd 3] [--go]

Run it with the huggingface_hub 2.5+ Python of hfjobs_routec.py (~/.cache/wallfacer/hf-latest-venv/bin/python).
Without --go it prints the jobs through `hf jobs run --dry-run` and spends nothing. --go uploads the checkout tar
(runs/<label>/inputs/checkout.tar of the private RUNS_REPO), submits detached and prints the job ids; each job
uploads its log and outputs to runs/<label>/outputs/<role>/. --go refuses an unclean tree: the jobs run HEAD.

- eval: `serve` (h200, Halo's vLLM image) runs the entry's vLLM launch line from the checkout root, the adapter
  served by its Hub id (`--lora-modules <id>=<id>`; --fallback: `hf download` of the adapter to a local dir, still
  served under the Hub id). `eval-client` (--client-flavor, Halo's hopper image) runs the eval_command with only
  VLLM_SERVER_URL set, on 10 dev rows, then cancels the server. Both jobs end by --max-usd (default $5: 30 min).
- train: one h200 job (hopper image) runs the entry's run.command with --max_steps=1 --report_to=none, without
  installing tilelang (the checkout's Halo falls back to halo/kernels/gated_delta_backward.py). Default cap $3
  (36 min). The rows dataset is private until published, so both smokes pass HF_TOKEN; the judges' run will not.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ADAPTER = "Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi"  # WF-1
BASE = "Qwen/Qwen3.6-35B-A3B"
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
VLLM_PATCHES_PATH = "/opt/vllm_patches:/opt/nccl_compat"
# The manifest's commands (competition/submission.yaml), verbatim; the smoke appends its own flags only.
EVAL_COMMAND = (
    "python -m wallfacer.eval --model {model} --seed 0 --dataset Von-Neumann/wallfacer-sophon "
    "--training_config wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml --max_workers 96"
)
RUN_COMMAND = (
    "PYTHONPATH=. torchrun --nproc_per_node=1 wallfacer/rft/offline_grpo_adv.py "
    "wallfacer/configs/wallfacer-qwen36-w3-grpo.yaml"
)
SERVE_LINE = (
    f"vllm serve {BASE} --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.9 --enable-auto-tool-choice "
    f"--tool-call-parser qwen3_xml --reasoning-parser qwen3 --chat-template {TEMPLATE} --enable-prefix-caching "
    "--moe-backend triton"
)
LORA_FLAGS = "--enable-lora --max-lora-rank 64 --lora-modules {name}={source}"
# The job command: fetch the checkout at the inputs commit, unpack it to /checkout and run this file's remote side.
BOOTSTRAP = (
    "import os, sys, tarfile; from huggingface_hub import hf_hub_download; "
    "p = hf_hub_download(os.environ['WF_REPO'], os.environ['WF_PREFIX'] + '/inputs/checkout.tar', "
    "repo_type='dataset', revision=os.environ['WF_INPUTS_REV']); "
    "tarfile.open(p).extractall('/checkout'); os.chdir('/checkout'); "
    "os.execv(sys.executable, [sys.executable, 'wallfacer/launch/hfjobs_judge_smoke.py', 'remote', sys.argv[1]])"
)
SMOKE_ROWS = 10


# --- remote side (stdlib and huggingface_hub only) ------------------------------------------------------------------


def remote_serve() -> None:
    source = name = os.environ.get("WF_LORA", "")
    if name and os.environ.get("WF_FALLBACK") == "1":
        from huggingface_hub import snapshot_download  # noqa: PLC0415 - in both images

        source = snapshot_download(name, local_dir="/adapter")
    cmd = shlex.split(SERVE_LINE) + (shlex.split(LORA_FLAGS.format(name=name, source=source)) if name else [])
    print(shlex.join(cmd), flush=True)  # noqa: T201
    os.execvpe(cmd[0], cmd, {**os.environ, "PYTHONPATH": VLLM_PATCHES_PATH, "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"})


def remote_run(role: str) -> None:
    """Run WF_COMMAND from the checkout root under the deadline, then upload its log and outputs and cancel the
    server (if any). The exit code goes to outputs/<role>/exit_code."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    t0 = time.monotonic()
    out = Path("/tmp/wf-out")
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **json.loads(os.environ.get("WF_COMMAND_ENV", "{}"))}
    if os.environ.get("WF_SERVER_JOB"):
        env["VLLM_SERVER_URL"] = f"http://{os.environ.get('HF_NETWORK_GROUP_PREFIX', '')}vllm:8000"
    left = float(os.environ["WF_DEADLINE_S"]) - (time.monotonic() - t0)
    print(f"{role}: {os.environ['WF_COMMAND']} (VLLM_SERVER_URL={env.get('VLLM_SERVER_URL')})", flush=True)  # noqa: T201
    try:
        with open(out / f"{role}.log", "w") as log:
            res = subprocess.run(shlex.split(os.environ["WF_COMMAND"]), env=env, stdout=log, stderr=subprocess.STDOUT,
                                 timeout=max(left, 1))  # fmt: skip
        code = str(res.returncode)
    except subprocess.TimeoutExpired:
        code = "deadline"
    (out / "exit_code").write_text(code + "\n")
    print((out / f"{role}.log").read_text()[-20_000:], f"\nexit: {code}", flush=True)  # noqa: T201
    api = HfApi()
    try:
        api.upload_folder(repo_id=os.environ["WF_REPO"], repo_type="dataset", folder_path=str(out),
                          path_in_repo=f"{os.environ['WF_PREFIX']}/outputs/{role}")  # fmt: skip
    finally:
        if server := os.environ.get("WF_SERVER_JOB"):
            namespace, job_id = server.split("/")
            api.cancel_job(job_id=job_id, namespace=namespace)
    sys.exit(0 if code == "0" else 1)


# --- local side -----------------------------------------------------------------------------------------------------


def plan(args: argparse.Namespace, label: str, rev: str, tar: bytes):  # noqa: ANN201 - hfjobs_routec.Plan
    from wallfacer.launch import hfjobs_routec as hf  # noqa: PLC0415 - local side only

    def spec(role: str, image: str, flavor: str, timeout_s: int, extra: dict[str, str], **kw) -> hf.JobSpec:  # noqa: ANN003
        env = {"WF_REPO": hf.RUNS_REPO, "WF_PREFIX": f"runs/{label}", "WF_INPUTS_REV": hf.INPUTS_REV_PLACEHOLDER}
        env |= {"PYTHONPATH": ""} if image == hf.VLLM_IMAGE else {}  # the wrapper runs without the vLLM patches
        return hf.JobSpec(role, image, flavor, timeout_s, env | extra, labels=hf._labels(label, args.kind, rev, role),
                          command=("python3", "-c", BOOTSTRAP, role), **kw)  # fmt: skip

    if args.kind == "eval":
        timeout_s = hf.timeout_for(args.max_usd, [hf.GPU_FLAVOR, args.client_flavor])
        model = ADAPTER if args.model == "lora" else BASE
        if args.rows:  # a committed train-split row file (Amendment 4's H): every row, seed 0
            n_rows = sum(1 for line in (Path(__file__).resolve().parents[2] / args.rows).open() if line.strip())
            rows_flags = f" --split train --dataset {args.rows} --allow_unfrozen --num_rows {n_rows}"
        else:
            rows_flags = f" --split dev --num_rows {SMOKE_ROWS}"
        passes = {"base": BASE, "lora": ADAPTER} if args.both else {"seed0": model}
        cmds = [
            EVAL_COMMAND.format(model=m) + rows_flags + (f" --max_workers {args.max_workers}" if args.max_workers else "")
            + f" --output_path /tmp/wf-out/{name}.json --save_trajectories /tmp/wf-out/{name}.trajectories.jsonl"
            + (f" > /tmp/wf-out/{name}.log 2>&1" if args.both else "")
            for name, m in passes.items()
        ]  # fmt: skip
        # --both: one server (base plus the WF-1 LoRA) and both passes at once on one client
        command = cmds[0] if not args.both else "bash -c " + shlex.quote(" & ".join(cmds) + " & wait")
        lora = (
            {"WF_LORA": ADAPTER, "WF_FALLBACK": "1" if args.fallback else "0"}
            if args.model == "lora" or args.both
            else {}
        )
        net = {"network_group": label}
        specs = [
            spec("serve", hf.VLLM_IMAGE, hf.GPU_FLAVOR, timeout_s, lora, secrets=("HF_TOKEN", "VLLM_API_KEY"),
                 network_alias="vllm", **net),
            spec("eval-client", hf.HALO_IMAGE, args.client_flavor, timeout_s,
                 {"WF_COMMAND": command, "WF_SERVER_JOB": hf.SERVER_JOB_PLACEHOLDER,
                  "WF_DEADLINE_S": str(hf.deadline_for(timeout_s, hf.HALO_IMAGE))},
                 secrets=("HF_TOKEN", "VLLM_API_KEY"), network_alias="client", **net),
        ]  # fmt: skip
        # pull + load (the LoRA Panel T load was 470 s) + 10 dev episodes (Phase 5: 64 episodes in 556 s at 64 workers;
        # 10 streams run each episode at full length, about 9 min)
        # --rows: H, 2 x 150 episodes at about 18k generated tokens and about 3,000 tok/s with 150 streams: 1,800 s
        expected_s = hf.PULL_ALLOWANCE_S[hf.VLLM_IMAGE] + 470 + (540 if not args.rows else 1800)
        served = "base and " + ADAPTER if args.both else model
        if args.model == "lora" or args.both:
            served += " (adapter downloaded to /adapter)" if args.fallback else " (adapter by Hub id)"
        lines = [f"server: {served}", f"client: {command}", "  with VLLM_SERVER_URL=http://<group>vllm:8000"]
    else:
        timeout_s = hf.timeout_for(args.max_usd, [hf.GPU_FLAVOR])
        env_part, _, rest = RUN_COMMAND.partition(" ")
        command = rest + " --max_steps=1 --report_to=none --output_dir=/tmp/wf-ckpt"
        cmd_env = json.dumps(dict([env_part.split("=", 1)]))
        specs = [
            spec("train", hf.HALO_IMAGE, hf.GPU_FLAVOR, timeout_s,
                 {"WF_COMMAND": command, "WF_COMMAND_ENV": cmd_env,
                  "WF_DEADLINE_S": str(hf.deadline_for(timeout_s, hf.HALO_IMAGE))}),
        ]  # fmt: skip
        expected_s = hf.PULL_ALLOWANCE_S[hf.HALO_IMAGE] + hf.TRAIN_SETUP_S + 60  # W3: 74 steps in 3,376 s
        lines = [f"train: {RUN_COMMAND} --max_steps=1 --report_to=none --output_dir=/tmp/wf-ckpt (no tilelang)"]
    lines.insert(0, f"checkout: git archive HEAD {rev} ({len(tar) / 1e6:.1f} MB tar), unpacked to /checkout")
    return hf.Plan(f"judge-{args.kind}", label, rev, {"checkout.tar": tar}, specs, expected_s, lines, {})


def main(argv: list[str]) -> None:
    if argv[:1] == ["remote"]:
        remote_serve() if argv[1] == "serve" else remote_run(argv[1])
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="kind", required=True)
    e = sub.add_parser("eval", help="The eval_command against the entry's vLLM line, 10 dev rows.")
    e.add_argument("--model", choices=("lora", "base"), default="lora")
    e.add_argument("--fallback", action="store_true", help="Serve the adapter from an `hf download` dir.")
    # HF placed the h200's network group where only h200 was offered to join it (Dec 4: cpu-xl, cpu-upgrade, l4x1,
    # l40sx1 and rtx-pro-6000 all refused), so the client, which uses only CPU, runs on a second h200.
    clients = ("h200", "l4x1", "l40sx1", "rtx-pro-6000", "cpu-upgrade", "cpu-xl")
    e.add_argument("--client-flavor", choices=clients, default="h200")
    e.add_argument("--rows", default=None, help="Committed row file (repo path), e.g. Amendment 4's H; all its rows.")
    e.add_argument("--both", action="store_true", help="Serve base + WF-1 LoRA; run base and WF-1 passes at once.")
    e.add_argument("--max-workers", type=int, default=None, help="eval_env --max_workers per pass (manifest: 96).")
    t = sub.add_parser("train", help="The run.command for one optimizer step.")
    for s, cap in ((e, 5.0), (t, 3.0)):
        s.add_argument("--max-usd", type=float, default=cap, help=f"Cost cap; sets the job timeouts (${cap}).")
        s.add_argument("--go", action="store_true", help="Upload the checkout and submit (bills the account).")
    args = p.parse_args(argv)
    if args.kind == "eval" and args.fallback and args.model != "lora":
        p.error("--fallback goes with --model lora")
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from wallfacer.launch import hfjobs_routec as hf  # noqa: PLC0415 - local side only

    if args.go:
        os.environ.pop("HF_HUB_OFFLINE", None)
        if dirty := hf._git("status", "--porcelain", "--untracked-files=no").strip():
            raise SystemExit(f"--go runs HEAD; commit first:\n{dirty}")
    rev = hf._git("rev-parse", "--short=12", "HEAD").strip()
    label = f"judge-{args.kind}{'-fallback' * getattr(args, 'fallback', False)}-{rev}-{time.strftime('%m%d-%H%M')}"
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=repo, check=True, capture_output=True).stdout
    the_plan = plan(args, label, rev, tar)
    hf.print_plan(the_plan, args.max_usd, args.go)
    if args.go:
        hf.go(the_plan, detach=True)
        print(f"  outputs: {hf.RUNS_REPO} runs/{label}/outputs/<role>/")  # noqa: T201
    else:
        hf.dry_run(the_plan)


if __name__ == "__main__":
    main(sys.argv[1:])
