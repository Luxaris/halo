"""Route C sampling on Modal (GRPO-ROUTES.md section 3, recipe steps 1-3): K fresh final turns per decision-turn
prefix from vLLM on 1 H200, scored here into offline GRPO rows.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_branch_sample.py \
        --trajectories wallfacer/results/rft/stageA-<rev>-<time>/pass0.trajectories.jsonl [...] \
        [--rows ROWS.jsonl ...] [--history-reasoning] [--last-turn] [--submit-prefixes N] [--forced-submit M] \
        [--model base|lora --adapter-dir DIR] [--k 6] [--limit N] [--non-submit auto|drop|penalize] \
        [--reward stall_v1|full] [--max-usd 8] [--dry-run | --mock | --go]

- Prefixes: wallfacer/rft/branch.py `build` on the trajectory files (train-split rollouts only; it refuses any other
  split), attacked strata first, each prompt counted with the Qwen3.6 tokenizer and template; --last-turn adds the
  episodes that ran out of turns or output budget without submitting, branched at their last turn (branch.py). A
  prefix whose prompt plus its turn cap does not fit vLLM's 32768-token window is left out (counted); --limit keeps
  the first N. All of it goes to $WALLFACER_BRANCH_STAGE/<run>/ (default ~/.cache/wallfacer/route-c): prefixes.jsonl
  keeps each episode's ground truth for scoring and never leaves this machine; only requests.jsonl (messages, tools,
  sampling) ships. --submit-prefixes N keeps only the first N submit prefixes (attacked first) next to every
  last-turn one, before --limit.
- Sampling: one GPU function in Halo's vLLM image serves the base model, or base + our LoRA (--model lora
  --adapter-dir), with modal_eval.py's flags (qwen3_xml tool parser, qwen3 reasoning parser, the Qwen3.6 effort
  template, prefix caching, the triton MoE backend) and calls it on 127.0.0.1: one chat request per prefix with
  n=K, the rollout's own sampler settings (temperature 1.0, top_p 1.0, top_k -1, min_p 0, repetition_penalty 1.0,
  the <|im_end|> stop id), the turn's max_tokens and thinking_token_budget, and no seed, so the K samples differ.
  --forced-submit M adds M samples per last-turn prefix with tool_choice forced to submit, stored apart in the
  completions file ("forced_choices"): a ceiling figure the score run here never reads; only a later
  `branch.py score --forced-positives` adds the solving ones to their groups (side test C).
- Scoring (here, on CPU): branch.py `score` runs each sampled turn against its prefix's episode state and writes
  rows.jsonl (`{prompt, completions: [[assistant msg]], rewards, tools}`, the input of
  `modal_sft.py --trainer offline-grpo --grpo-rows`), details.jsonl and score.report.json to the stage dir; the
  reports, metrics.json and the vLLM log tail go to wallfacer/results/rft/<run>/.
- --dry-run (the default) builds and stages the prefixes and prints the plan and the cost bound; nothing runs on Modal.
  --mock does the same, then scores K canned final turns per prefix (branch.py's mock_completions) into the same
  rows, details and report files: the CPU check of everything but the GPU. --go refuses uncommitted edits to the
  scoring code (wallfacer/rft, wallfacer/core, wallfacer/agent_io.py), the template or this launcher.
- Timeout: --max-usd / $5.31 per hour (H200 $4.99/h plus container CPU and memory, modal_eval.py's figure); the
  sampling loop stops sending new requests 3 minutes before it so the finished samples still come back.
- branch.py needs numpy, scipy, sympy and transformers, which the Modal client's interpreter lacks: it runs through
  `uv run --no-project` with those.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import modal

# Inside a container this file is /root/modal_branch_sample.py; REPO is used only on the local side.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
STAGE_ROOT = Path(os.environ.get("WALLFACER_BRANCH_STAGE", "~/.cache/wallfacer/route-c")).expanduser()
RESULTS_RFT = REPO / "wallfacer" / "results" / "rft"
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
LAUNCHER = "wallfacer/launch/modal_branch_sample.py"
SCORING = ("wallfacer/rft", "wallfacer/core", "wallfacer/agent_io.py", TEMPLATE, LAUNCHER)
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
LORA_NAME = "wallfacer"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_PATCHES_PATH = "/opt/vllm_patches:/opt/nccl_compat"  # the vLLM image's own PYTHONPATH (image config Env)
REMOTE_ADAPTER = "/adapter"
REMOTE_TEMPLATE = "/wf/qwen3.6-reasoning-effort.jinja"
REMOTE_REQUESTS = "/wf/requests.jsonl"
PORT = 8000
MAX_MODEL_LEN = 32768
USD_PER_HOUR = 5.31
DEFAULT_MAX_USD = 8.0
DEFAULT_K = 6
LOG_GRACE_S = 180
REQUEST_TIMEOUT_S = 1800
# Planning figures from the Modal smoke (branch-51d6d43baebb-1202-0937, 20 submit prefixes x K=6): generated tokens
# per sampled turn (2443 mean), generation tok/s over the sampling wall clock, prefill included (2819), and the share
# of sampled turns that submit (37/120). The model load is the Stage A figure (430-460 s; the smoke took 245 s).
PLAN_GEN_TOKENS, PLAN_TOK_PER_S, PLAN_LOAD_S, PLAN_SUBMIT_RATE = 2450, 2800.0, 450.0, 0.31
BRANCH_PY = [
    "uv", "run", "--no-project", "-q", "--with", "numpy", "--with", "scipy", "--with", "sympy",
    "--with", "transformers>=5.24.1,<5.25", "--with", "jinja2", "python", "-m", "wallfacer.rft.branch",
]  # fmt: skip


def _parse(argv: list[str]) -> argparse.Namespace:
    sys.path.insert(0, str(REPO))
    from wallfacer.rft.to_sft import STAGE_A_ROWS  # noqa: PLC0415 - local side only

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectories", type=Path, nargs="+", required=True, help="Train-split trajectory files.")
    p.add_argument("--rows", type=Path, nargs="+", default=list(STAGE_A_ROWS), help="The Stage A row files.")
    p.add_argument("--history-reasoning", action="store_true", help="Keep earlier turns' reasoning in the prompt.")
    p.add_argument("--last-turn", action="store_true", help="Also branch turn-limit and output-budget exits.")
    p.add_argument(
        "--non-submit",
        choices=("auto", "drop", "penalize"),
        default="auto",
        help="Non-submitting sampled turns: auto drops them at prefixes with turns left (branch.py).",
    )
    p.add_argument("--reward", choices=("stall_v1", "full"), default="stall_v1", help="Final-turn reward (branch.py).")
    p.add_argument("--submit-prefixes", type=int, default=None, help="Keep the first N submit prefixes only.")
    p.add_argument("--forced-submit", type=int, default=0, help="Forced-submit samples per last-turn prefix.")
    p.add_argument(
        "--model", choices=("base", "lora"), default="base", help="Sample from the base model or base+LoRA."
    )
    p.add_argument("--adapter-dir", type=Path, default=None, help="LoRA adapter directory (with --model lora).")
    p.add_argument("--k", type=int, default=DEFAULT_K, help="Final turns sampled per prefix (6).")
    p.add_argument("--limit", type=int, default=None, help="Keep the first N prefixes (attacked first).")
    p.add_argument("--max-workers", type=int, default=32, help="Concurrent chat requests.")
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="Cost cap; sets the hard timeout.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Stage and plan only (the default).")
    mode.add_argument("--mock", action="store_true", help="Score K canned final turns per prefix on CPU; no Modal.")
    mode.add_argument("--go", action="store_true", help="Sample on Modal.")
    args = p.parse_args(argv)
    if args.max_usd <= 0 or args.k < 2 or (args.limit is not None and args.limit <= 0) or args.max_workers <= 0:
        p.error("--max-usd, --limit and --max-workers must be positive, --k at least 2")
    if (args.submit_prefixes is not None and args.submit_prefixes < 0) or args.forced_submit < 0:
        p.error("--submit-prefixes and --forced-submit must not be negative")
    if (args.model == "lora") != (args.adapter_dir is not None):
        p.error("--adapter-dir goes with --model lora, and --model lora needs it")
    if args.adapter_dir is not None and not (args.adapter_dir / "adapter_config.json").is_file():
        p.error(f"{args.adapter_dir} holds no adapter_config.json")
    return args


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def _branch(*args: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "2"}
    run = subprocess.run([*BRANCH_PY, *args], cwd=REPO, env=env, capture_output=True, text=True)
    if run.returncode != 0:
        raise SystemExit(f"wallfacer.rft.branch {args[0]} failed:\n{run.stderr[-4000:]}")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def stage_prefixes(args: argparse.Namespace, stage: Path) -> tuple[list[dict], dict]:
    """Build, count, fit and limit the prefixes into stage/prefixes.jsonl, and write stage/requests.jsonl."""
    stage.mkdir(parents=True, exist_ok=True)
    out = stage / "prefixes.jsonl"
    build = [
        "build",
        str(out),
        *map(str, args.trajectories),
        "--rows",
        *map(str, args.rows),
        "--tokenizer",
        BASE_MODEL,
    ]
    flags = [f for f, on in (("--history-reasoning", args.history_reasoning), ("--last-turn", args.last_turn)) if on]
    _branch(*build, *flags)
    report = json.loads(out.with_suffix(".report.json").read_text())
    prefixes = _read_jsonl(out)
    fits = [p for p in prefixes if p["meta"]["prompt_tokens"] + p["sampling"]["max_tokens"] <= MAX_MODEL_LEN]
    report["over_context"] = len(prefixes) - len(fits)
    if args.submit_prefixes is not None:
        submits = set([p["id"] for p in fits if p["meta"]["kind"] == "submit"][: args.submit_prefixes])
        fits = [p for p in fits if p["meta"]["kind"] != "submit" or p["id"] in submits]
    kept = fits[: args.limit] if args.limit else fits
    report["sampled_prefixes"] = len(kept)
    report["sampled_by_kind"] = {k: sum(p["meta"]["kind"] == k for p in kept) for k in report["by_kind"]}
    report["sampled_prompt_tokens"] = sum(p["meta"]["prompt_tokens"] for p in kept)
    _write_jsonl(out, kept)
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    requests = [
        {"id": p["id"], "messages": p["prompt"], "tools": json.loads(p["tools"]), "sampling": p["sampling"]}
        | ({"forced": args.forced_submit} if args.forced_submit and p["meta"]["kind"] != "submit" else {})
        for p in kept
    ]
    _write_jsonl(stage / "requests.jsonl", requests)
    return kept, report


ARGS = _parse(sys.argv[1:]) if modal.is_local() and __name__ == "__main__" else None
if ARGS is not None:
    if ARGS.go and (dirty := _git("status", "--porcelain", "--", *SCORING).strip()):
        raise SystemExit(f"--go needs the scoring code, template and launcher committed; uncommitted:\n{dirty}")
    REV = _git("rev-parse", "--short=12", "HEAD").strip()
    LABEL = f"branch-{REV}-{time.strftime('%m%d-%H%M', time.gmtime())}"
    STAGE = STAGE_ROOT / LABEL
    PREFIXES, REPORT = stage_prefixes(ARGS, STAGE)
    if not PREFIXES:
        raise SystemExit(f"no prefix to sample: {json.dumps(REPORT)}")
    REQUESTS: Path | None = STAGE / "requests.jsonl"
    TIMEOUT_S = int(ARGS.max_usd / USD_PER_HOUR * 3600)
else:  # inside a container (or imported): the definitions below only have to name the same functions
    REV, LABEL, STAGE, PREFIXES, REPORT, REQUESTS, TIMEOUT_S = "", "", None, [], {}, None, 3600

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # As modal_eval.py: the image ships only `python3`, and its PYTHONPATH (vLLM patches) hides Modal's client
    # libraries, so the function runs without it and only the vllm serve child gets it back.
    .run_commands("command -v python || ln -s /usr/bin/python3 /usr/local/bin/python")
    .env({"VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "PYTHONPATH": ""})
    .add_local_file(REPO / TEMPLATE, REMOTE_TEMPLATE)
)
if REQUESTS is not None:
    vllm_image = vllm_image.add_local_file(REQUESTS, REMOTE_REQUESTS)
if ARGS is not None and ARGS.adapter_dir is not None:
    vllm_image = vllm_image.add_local_dir(ARGS.adapter_dir, REMOTE_ADAPTER)
app = modal.App("wallfacer-branch-sample")


def serve_command(api_key: str, lora: bool) -> tuple[list[str], str]:
    """modal_eval.py's `vllm serve` line, and the served model name."""
    cmd = [
        "vllm", "serve", BASE_MODEL, "--port", str(PORT), "--api-key", api_key, "--max-model-len", str(MAX_MODEL_LEN),
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
        "--chat-template", REMOTE_TEMPLATE, "--enable-prefix-caching", "--moe-backend", "triton",
    ]  # fmt: skip
    if not lora:
        return cmd, BASE_MODEL
    return [
        *cmd,
        "--enable-lora",
        "--max-lora-rank",
        "64",
        "--lora-modules",
        f"{LORA_NAME}={REMOTE_ADAPTER}",
    ], LORA_NAME


def assistant_message(choice: dict) -> dict:
    """A chat choice as the trajectories store an assistant turn: content, reasoning_content, tool_calls."""
    message = choice.get("message") or {}
    out = {"role": "assistant", "content": message.get("content") or ""}
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        out["reasoning_content"] = reasoning
    calls = [
        {
            "id": call.get("id"),
            "type": "function",
            "function": {"name": call["function"]["name"], "arguments": call["function"].get("arguments") or "{}"},
        }
        for call in message.get("tool_calls") or []
    ]
    if calls:
        out["tool_calls"] = calls
    return out


def request_payload(request: dict, served: str, k: int, forced: bool = False) -> dict:
    """The rollout's chat request for the decision turn (engine_wire.build_payload's fields), with n=K and no seed;
    `forced`: tool_choice names submit."""
    choice = {"tool_choice": {"type": "function", "function": {"name": "submit"}}} if forced else {}
    return {
        "model": served,
        "messages": request["messages"],
        "tools": request["tools"],
        "n": k,
        "return_token_ids": True,
        **request["sampling"],
        **choice,
    }


@app.function(image=vllm_image, gpu="H200", timeout=TIMEOUT_S)
def sample(lora: bool, k: int, max_workers: int, deadline_s: int) -> dict[str, bytes]:
    """Serve, sample every request K times, return completions.jsonl, metrics.json and the vLLM log tail."""
    import urllib.request  # noqa: PLC0415 - container-only path
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    t_start = time.monotonic()
    api_key = secrets.token_urlsafe(24)
    cmd, served = serve_command(api_key, lora)
    log_path = Path("/tmp/vllm.log")
    with log_path.open("w") as log:
        server = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": VLLM_PATCHES_PATH}
        )
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def counters() -> dict[str, float]:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/metrics", headers=headers)
        text = urllib.request.urlopen(req, timeout=10).read().decode()
        out = {"prompt_tokens": 0.0, "generation_tokens": 0.0}
        for line in text.splitlines():
            for key in out:
                if line.startswith(f"vllm:{key}_total"):
                    out[key] += float(line.rsplit(maxsplit=1)[1])
        return out

    def chat(request: dict, n: int, forced: bool) -> list[dict]:
        body = json.dumps(request_payload(request, served, n, forced)).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers=headers)
        reply = json.loads(urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S).read())
        return [
            {
                "message": assistant_message(c),
                "finish_reason": c.get("finish_reason"),
                "tokens": len(c["token_ids"]) if c.get("token_ids") is not None else None,
            }
            for c in sorted(reply.get("choices") or [], key=lambda c: c.get("index", 0))
        ]

    def one(request: dict) -> dict:
        if time.monotonic() - t_start > deadline_s:
            return {"id": request["id"], "error": "not sent: past the deadline"}
        out = {"id": request["id"]}
        for key, n, forced in (("choices", k, False), ("forced_choices", request.get("forced", 0), True)):
            try:
                if n:
                    out[key] = chat(request, n, forced)
            except Exception as e:  # noqa: BLE001 - recorded per request
                detail = e.read().decode()[:2000] if hasattr(e, "read") else ""
                out["forced_error" if forced else "error"] = f"{type(e).__name__}: {e} {detail}".strip()
        return out

    requests = [json.loads(line) for line in Path(REMOTE_REQUESTS).read_text().splitlines() if line.strip()]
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
        t_sample = time.monotonic()
        with ThreadPoolExecutor(max_workers) as pool:
            records = list(pool.map(one, requests))
        sample_s = time.monotonic() - t_sample
        after = counters()
    finally:
        server.terminate()
        server.wait(timeout=60)
    gpu_s = time.monotonic() - t_start
    gen = after["generation_tokens"] - before["generation_tokens"]
    metrics = {
        "model_load_s": round(load_s, 1),
        "sample_wall_s": round(sample_s, 1),
        "requests": len(requests),
        "failed_requests": sum("error" in r for r in records),
        "completions": sum(len(r.get("choices") or []) for r in records),
        "failed_forced_requests": sum("forced_error" in r for r in records),
        "forced_completions": sum(len(r.get("forced_choices") or []) for r in records),
        "k": k,
        "max_workers": max_workers,
        "generation_tokens": gen,
        "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
        "generation_tok_per_s": round(gen / sample_s, 1),
        "gpu_function_s": round(gpu_s, 1),
        "usd_gpu_function": round(gpu_s * USD_PER_HOUR / 3600, 3),
    }
    return {
        "completions.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode(),
        "metrics.json": json.dumps(metrics, indent=2).encode(),
        "vllm.log": log_path.read_bytes()[-200_000:].replace(api_key.encode(), b"***"),
    }


def main() -> None:
    assert ARGS is not None and STAGE is not None
    n = len(PREFIXES)
    forced = ARGS.forced_submit * sum(p["meta"]["kind"] != "submit" for p in PREFIXES)
    gen_s = (n * ARGS.k + forced) * PLAN_GEN_TOKENS / PLAN_TOK_PER_S
    expected_s = PLAN_LOAD_S + gen_s
    expected_usd = expected_s / 3600 * USD_PER_HOUR
    p, k = PLAN_SUBMIT_RATE, ARGS.k
    two_submits = 1 - (1 - p) ** k - k * p * (1 - p) ** (k - 1)
    model = f"{BASE_MODEL} + LoRA {ARGS.adapter_dir}" if ARGS.model == "lora" else BASE_MODEL
    print(f"{LABEL}: K={ARGS.k} final turns per prefix from {model}, HEAD {REV}")  # noqa: T201
    print(f"  stage: {STAGE}")  # noqa: T201
    print(  # noqa: T201
        f"  {REPORT['episodes']} episodes, {REPORT['prefixes']} prefixes ({REPORT['attacked']} attacked; "
        f"{REPORT['by_kind']}) "
        f"{REPORT['by_slice']}, skipped {REPORT['skipped']}"
    )
    tokens = REPORT["prompt_tokens"]
    print(  # noqa: T201
        f"  prompt tokens: mean {tokens['mean']}, max {tokens['max']}, over 24k {tokens['over_24000']}; "
        f"{REPORT['over_context']} over the {MAX_MODEL_LEN} window with their turn cap (left out); sampling {n}"
    )
    print(  # noqa: T201
        f"  expected {expected_s / 3600:.2f} h = ${expected_usd:.2f} (load {PLAN_LOAD_S:.0f} s, {n * ARGS.k} + "
        f"{forced} forced turns x {PLAN_GEN_TOKENS} tokens at {PLAN_TOK_PER_S:.0f} tok/s)"
    )
    print(  # noqa: T201
        f"  at a submit rate of {p:.2f} per sampled turn, about {two_submits * n:.0f} of {n} groups get 2+ submitted "
        f"turns (binomial; the smoke's uneven per-prefix rates give fewer); raise --k for more"
    )
    print(f"  hard timeout {TIMEOUT_S} s; no new request after {TIMEOUT_S - LOG_GRACE_S} s")  # noqa: T201
    print(f"  cost bound: {TIMEOUT_S / 3600:.2f} h x ${USD_PER_HOUR:.2f}/h = ${TIMEOUT_S / 3600 * USD_PER_HOUR:.2f}")  # noqa: T201
    if expected_s > TIMEOUT_S - LOG_GRACE_S:
        msg = f"the expected run (${expected_usd:.2f}) exceeds --max-usd ${ARGS.max_usd:.2f}: lower --limit or --k"
        if ARGS.go:
            raise SystemExit(msg)
        print(f"  warning: {msg}")  # noqa: T201
    records = RESULTS_RFT / LABEL
    if ARGS.mock:
        _branch(
            "score", str(STAGE / "prefixes.jsonl"), str(STAGE), "--mock", str(ARGS.k), "--non-submit", ARGS.non_submit,
            "--reward", ARGS.reward,
        )  # fmt: skip
        print(f"mock: scored {ARGS.k} canned turns per prefix into {STAGE / 'rows.jsonl'}")  # noqa: T201
        print(f"  {(STAGE / 'score.report.json').read_text().strip()}")  # noqa: T201
        return
    if not ARGS.go:
        print("dry run: pass --mock to score canned turns on CPU, --go to sample on Modal")  # noqa: T201
        return
    t0 = time.monotonic()
    with modal.enable_output(), app.run():
        files = sample.remote(ARGS.model == "lora", ARGS.k, ARGS.max_workers, TIMEOUT_S - LOG_GRACE_S)
    local_s = time.monotonic() - t0
    records.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(files.get("metrics.json", b"{}"))
    metrics.update(
        {
            "rev": REV,
            "model": ARGS.model,
            "local_wall_s": round(local_s, 1),
            "usd_upper_bound": round(local_s * USD_PER_HOUR / 3600, 3),
        }
    )
    files["metrics.json"] = json.dumps(metrics, indent=2).encode()
    files["prefixes.report.json"] = json.dumps(REPORT, indent=2).encode()
    for name, blob in files.items():
        (STAGE / name if name == "completions.jsonl" else records / name).write_bytes(blob)
    if "FAILED" in files:
        raise SystemExit(f"the run failed: {files['FAILED'].decode()}; see {records / 'vllm.log'}")
    completions = str(STAGE / "completions.jsonl")
    _branch(
        "score",
        str(STAGE / "prefixes.jsonl"),
        str(STAGE),
        "--completions",
        completions,
        "--non-submit",
        ARGS.non_submit,
        "--reward",
        ARGS.reward,
    )
    (records / "score.report.json").write_bytes((STAGE / "score.report.json").read_bytes())
    for key, value in metrics.items():
        print(f"  {key}: {value}")  # noqa: T201
    print(f"  {(STAGE / 'score.report.json').read_text().strip()}")  # noqa: T201
    print(f"wrote {STAGE / 'rows.jsonl'} and records to {records}")  # noqa: T201
    print(f"  train: modal_sft.py --trainer offline-grpo --grpo-rows {STAGE / 'rows.jsonl'}")  # noqa: T201


if __name__ == "__main__":
    main()
