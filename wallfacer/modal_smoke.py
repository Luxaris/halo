"""Phase 1a image smoke (ENDGAME-PLAN.md): load Wallfacer inside Halo's hopper-1.3.0 image on a Modal CPU container.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m modal run wallfacer/modal_smoke.py

Run it with a local interpreter that can import Halo (torch, transformers, ray) and modal, from the repo root. It
ships a snapshot of the committed HEAD's wallfacer/ (git archive, so other edits in the worktree stay out) plus the
dataset jsonl files, then runs the five Phase 1a checks in the container:

1. pytest wallfacer/tests;
2. import wallfacer.env and resolve "wallfacer" in Halo's environment registry;
3. parse the env-GRPO configs with the launcher's own argument parser (the dataclasses of
   scripts/training/grpo/environmental.py main());
4. scripted episodes through reset and step (run_experiment, a numpy compute call in the local sandbox, submit of the
   true law and of a wrong one), compared with the same episodes run locally: rewards must match to 1e-6;
5. wallfacer/eval.py against OpenRouter with 2 examples (Halo's eval_env.py loop end to end).

The OpenRouter key goes in as an ephemeral secret for this run only and is scrubbed from every log. No Modal Volume is
used: everything worth keeping is returned and written to wallfacer/results/phase1a.log.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
SNAPSHOT = Path.home() / ".cache" / "wallfacer" / "smoke-src"
DATA = Path.home() / ".cache" / "wallfacer" / "data"
LOG = REPO / "wallfacer" / "results" / "phase1a.log"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
WORKSPACE = "/workspace"
REMOTE_DATA = "/workspace/wfdata"
CONFIGS = ("wallfacer-qwen35-9b.yaml", "wallfacer-qwen36-35b-a3b.yaml")
EVAL_CMD = [
    "python", "wallfacer/eval.py", "--base_url", "https://openrouter.ai/api/v1",
    "--model", "qwen/qwen3.6-35b-a3b", "--num_examples", "2",
]  # fmt: skip
EPISODE_ROWS = 2  # first dev rows: one decay (Sophon countdown), one collider (clean)
TOLERANCE = 1e-6


def _env_key(name: str) -> str:
    value = os.environ.get(name, "")
    if value:
        return value
    env_file = REPO / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return ""


def _snapshot() -> str:
    """wallfacer/ as committed at HEAD, extracted fresh; returns the commit."""
    shutil.rmtree(SNAPSHOT, ignore_errors=True)
    SNAPSHOT.mkdir(parents=True)
    archive = subprocess.run(["git", "archive", "HEAD", "wallfacer"], cwd=REPO, check=True, capture_output=True)
    subprocess.run(["tar", "-x", "-C", str(SNAPSHOT)], input=archive.stdout, check=True)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True)
    return head.stdout.strip()


if modal.is_local():
    HEAD = _snapshot()
    _secret = modal.Secret.from_dict({"OPENROUTER_API_KEY": _env_key("OPENROUTER_API_KEY")})
else:
    HEAD = ""
    _secret = modal.Secret.from_dict({})

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": WORKSPACE, "OMP_NUM_THREADS": "4", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(SNAPSHOT / "wallfacer", f"{WORKSPACE}/wallfacer")
    .add_local_dir(DATA, REMOTE_DATA, ignore=lambda p: p.suffix != ".jsonl")
)
app = modal.App("wallfacer-phase1a-smoke")


# ---------------------------------------------------------------------------------------------- shared episode code


def run_episodes(data_dir: str) -> list[dict]:
    """The scripted episodes on the first EPISODE_ROWS dev rows, each submitted with the true law and with twice it.
    The env is built through the registry with the Qwen3.5 config's environment_kwargs and the local sandbox."""
    import yaml

    import wallfacer
    import wallfacer.env  # noqa: F401  registers "wallfacer"
    from halo.environments.registry import build_environment

    cfg = yaml.safe_load((Path(wallfacer.__file__).parent / "configs" / CONFIGS[0]).read_text())
    env = build_environment("wallfacer", {**cfg["environment_kwargs"], "sandbox_backend": "local"})
    with open(Path(data_dir) / "dev.jsonl") as f:
        rows = [json.loads(line) for _, line in zip(range(EPISODE_ROWS), f)]
    out = []
    try:
        for i, row in enumerate(rows):
            spec = json.loads(row["answer"])
            ctx = {"answer": row["answer"], "domain": row["domain"], "sophon": row.get("sophon")}
            inputs = {k: (lo + hi) / 2 for k, (lo, hi) in spec["train_region"].items()}
            for kind, law in (("true", spec["law"]), ("wrong", f"2*({spec['law']})")):
                calls = [
                    ("run_experiment", {"inputs": inputs, "instrument": spec["instruments"][0], "repeats": 3}),
                    (
                        "compute",
                        {
                            "code": "import json, numpy as np\nobs = json.load(open('observations.json'))\n"
                            "v = np.array([o['value'] for o in obs], dtype=float)\n"
                            "print('numpy', np.__version__, 'n', len(v), 'mean', float(v.mean()))"
                        },
                    ),
                    ("submit", {"law": law, "flagged_observations": [], "confidence": 0.9}),
                ]
                ids, _ = env.reset([row["prompt"]], [ctx])
                steps = []
                for turn, (name, args) in enumerate(calls):
                    tool_calls = [
                        {"id": f"c{turn}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                    ]
                    (step,) = env.step(ids, [""], [{**ctx, "tool_calls": tool_calls}])
                    reply = step.trajectory.messages[-1].content if step.trajectory.messages else ""
                    steps.append({"tool": name, "reward": step.reward, "done": step.done, "reply": str(reply)[:300]})
                (traj,) = env.get_trajectories(ids)
                metrics = env.rollout_metrics(traj)
                out.append(
                    {
                        "row": i,
                        "domain": row["domain"],
                        "sophon": spec["sophon"]["strategy"],
                        "law": kind,
                        "total_reward": traj.total_reward,
                        "objective": metrics.get("outcome/law"),
                        "done": traj.done,
                        "steps": steps,
                        "metrics": {k: v for k, v in metrics.items() if k.startswith(("outcome/", "reward/"))},
                    }
                )
                env.cleanup(ids)
    finally:
        env.close()
    return out


# ---------------------------------------------------------------------------------------------- the container side


def _scrub(text: str) -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    return text.replace(key, "<OPENROUTER_API_KEY>") if key else text


def _shell(cmd: list[str], timeout: int) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=WORKSPACE, capture_output=True, text=True, timeout=timeout)
        return p.returncode, _scrub(p.stdout + p.stderr)
    except subprocess.TimeoutExpired as e:
        return -1, _scrub(f"TIMEOUT after {timeout}s\n{e.stdout or ''}{e.stderr or ''}")


def _check(name: str, fn) -> dict:
    t0 = time.time()
    try:
        ok, evidence, detail = fn()
    except Exception:
        ok, evidence, detail = False, "exception", _scrub(traceback.format_exc())
    result = {"check": name, "ok": ok, "evidence": evidence, "detail": detail, "seconds": round(time.time() - t0, 1)}
    print(f"[{name}] {'PASS' if ok else 'FAIL'} ({result['seconds']}s): {evidence}\n{detail[-4000:]}", flush=True)
    return result


def _environment() -> tuple[bool, str, str]:
    import importlib.metadata as md

    lines = [f"python {sys.executable} {sys.version.split()[0]}", f"cwd {os.getcwd()}"]
    for pkg in ("halo", "whitehalo", "torch", "transformers", "ray", "numpy", "sympy", "scipy", "pytest"):
        try:
            lines.append(f"{pkg} {md.version(pkg)}")
        except md.PackageNotFoundError:
            lines.append(f"{pkg} not installed")
    lines.append("bins " + " ".join(f"{b}={shutil.which(b)}" for b in ("python", "python3", "uv", "uvx", "vllm")))
    lines.append(f"nproc {os.cpu_count()}")
    return True, lines[0], "\n".join(lines)


def _pytest() -> tuple[bool, str, str]:
    cmd = ["python", "-m", "pytest", "-c", "/dev/null", "--rootdir", ".", "-q", "-p", "no:cacheprovider"]
    rc, out = _shell([*cmd, "wallfacer/tests"], timeout=20 * 60)
    tail = [line for line in out.strip().splitlines() if line.strip()]
    return rc == 0, (tail[-1] if tail else f"rc={rc}"), "\n".join(tail[-40:])


def _registry() -> tuple[bool, str, str]:
    import wallfacer.env  # noqa: F401
    from halo.environments.registry import get_registered_environments, resolve_environment

    entry = resolve_environment("wallfacer")
    names = get_registered_environments()
    ok = "wallfacer" in names and entry is not None
    return ok, f"resolve_environment('wallfacer') -> {entry!r}", f"registered: {names}"


def _configs() -> tuple[bool, str, str]:
    from halo.configs.parser import HaloArgumentParser
    from scripts.training.grpo import environmental as grpo

    types = (
        grpo.EnvironmentalGRPOScriptArguments,
        grpo.EnvironmentConfig,
        grpo.AsyncRolloutConfig,
        grpo.GRPOConfig,
        grpo.ModelArguments,
        grpo.ParallelismArguments,
    )
    ok, evidence, detail = True, [], []
    for name in CONFIGS:
        path = Path(WORKSPACE) / "wallfacer" / "configs" / name
        if not path.exists():
            evidence.append(f"{name}: not in the HEAD snapshot")
            continue
        try:
            parser = HaloArgumentParser(types)
            parsed = parser.parse_dict(parser.load_values([str(path)]))
            env_cfg = next(p for p in parsed if isinstance(p, grpo.EnvironmentConfig))
            evidence.append(f"{name}: parsed ({len(parsed)} dataclasses)")
            detail.append(f"{name}: {env_cfg!r}"[:1500])
        except Exception:
            ok = False
            evidence.append(f"{name}: REFUSED")
            detail.append(f"{name}:\n{traceback.format_exc()}")
    return ok, "; ".join(evidence), "\n".join(detail)


def _episodes(holder: dict) -> tuple[bool, str, str]:
    eps = run_episodes(REMOTE_DATA)
    holder["episodes"] = eps
    ok = all(e["done"] for e in eps) and all(
        (e["objective"] or 0) > 0.9 if e["law"] == "true" else (e["objective"] or 0) < 0.5 for e in eps
    )
    summary = ", ".join(f"row{e['row']}/{e['law']}: obj={e['objective']:.4f} R={e['total_reward']:.6f}" for e in eps)
    return ok, summary, json.dumps(eps, indent=1)[:8000]


def _eval() -> tuple[bool, str, str]:
    rc, out = _shell(EVAL_CMD, timeout=25 * 60)
    lines = [line for line in out.strip().splitlines() if line.strip()]
    hit = [line for line in lines if "success@" in line or "solve_rate" in line or "outcome/" in line]
    evidence = hit[-1] if hit else (lines[-1] if lines else f"rc={rc}")
    return rc == 0, f"rc={rc}; {evidence.strip()[:300]}", "\n".join(lines[-80:])


@app.function(image=image, cpu=4.0, memory=16384, timeout=45 * 60, secrets=[_secret])
def smoke() -> dict:
    os.chdir(WORKSPACE)
    holder: dict = {}
    results = [
        _check("env", _environment),
        _check("1 pytest", _pytest),
        _check("2 registry", _registry),
        _check("3 configs", _configs),
        _check("4 episodes", lambda: _episodes(holder)),
        _check("5 eval", _eval),
    ]
    return {"results": results, "episodes": holder.get("episodes", [])}


# ---------------------------------------------------------------------------------------------- the local side


def _compare(local: list[dict], remote: list[dict]) -> tuple[bool, list[str]]:
    lines, ok = [], len(local) == len(remote) and bool(local)
    for a, b in zip(local, remote):
        diffs = [abs(a["total_reward"] - b["total_reward"])]
        diffs += [abs(x["reward"] - y["reward"]) for x, y in zip(a["steps"], b["steps"])]
        good = max(diffs) <= TOLERANCE and len(a["steps"]) == len(b["steps"])
        ok &= good
        lines.append(
            f"row{a['row']} {a['domain']} sophon={a['sophon']} law={a['law']}: local R={a['total_reward']:.9f} "
            f"remote R={b['total_reward']:.9f} max|diff|={max(diffs):.2e} objective={b['objective']} "
            f"{'MATCH' if good else 'MISMATCH'}"
        )
    return ok, lines


@app.local_entrypoint()
def main() -> None:
    key = _env_key("OPENROUTER_API_KEY")
    sys.path[:0] = [str(SNAPSHOT), str(REPO)]  # the HEAD snapshot's wallfacer, the checkout's halo
    t0 = time.time()
    try:
        local, local_err = run_episodes(str(DATA)), ""
    except Exception:
        local, local_err = [], traceback.format_exc()
    remote = smoke.remote()
    match_ok, match_lines = _compare(local, remote["episodes"])
    log = [f"Phase 1a image smoke, HEAD {HEAD}, image {IMAGE}, {time.strftime('%Y-%m-%d %H:%M:%S %Z')}"]
    for r in remote["results"]:
        log.append(f"\n=== [{r['check']}] {'PASS' if r['ok'] else 'FAIL'} ({r['seconds']}s): {r['evidence']}")
        log.append(r["detail"])
    log.append(f"\n=== [4b reward match vs local, tol {TOLERANCE}] {'PASS' if match_ok else 'FAIL'}")
    log += match_lines or [f"no comparison; local error:\n{local_err}"]
    log.append(f"\nwall time {time.time() - t0:.0f}s")
    text = "\n".join(log)
    if key:
        text = text.replace(key, "<OPENROUTER_API_KEY>")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(text + "\n")
    print("\n".join(line for line in text.splitlines() if line.startswith("===") or "MATCH" in line))
    print(f"log: {LOG}")
