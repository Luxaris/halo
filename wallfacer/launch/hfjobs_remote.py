"""Inside a Hugging Face Job: the GPU and eval side of wallfacer/launch/hfjobs_routec.py (Route C).

    python3 hfjobs_remote.py sample|train|serve|eval-client

The local launcher uploads this file with the run's inputs to the private runs dataset repo; the job command downloads
it at the pinned inputs commit and runs one role. Standard library plus huggingface_hub only (both Halo images carry
it). Every role reads job.json from the inputs, writes its outputs to /wf/out and uploads them with upload_folder to
<prefix>/outputs/<role> in the same repo, in a `finally`, so a failed or deadline-stopped run still returns its logs.
Nothing is written to a mounted bucket.

- sample (vLLM image, h200): modal_branch_sample.py's `sample` function: vllm serve the base model (or base + the
  LoRA) and send every request in requests.jsonl with n=K; completions.jsonl, metrics.json, vllm.log.
- train (hopper image, h200): modal_sft.py's `train` for --trainer offline-grpo: torchrun scripts/training/grpo/
  offline.py on the shipped config and rows; the last checkpoint's adapter goes to the private adapter model repo
  under <label>/, the log, trainer_state.json and metrics.json to the outputs.
- serve (vLLM image, h200, network alias `vllm`): modal_eval.py's server half, `vllm serve` in the foreground; the
  eval client cancels this job when it is done, and the job's --timeout is the backstop.
- eval-client (hopper image, CPU flavor, same network group): modal_eval.py's `run_eval`: waits for the server,
  then one wallfacer/eval.py pass per run in job.json, with the vLLM token counters read before and after.

Environment (set by the launcher): WF_REPO, WF_PREFIX (runs/<label>), WF_INPUTS_REV (the inputs commit),
WF_DEADLINE_S (seconds after container start at which work stops so the outputs still upload), HF_TOKEN (secret),
and for serve/eval-client VLLM_API_KEY (secret, shared) and WF_SERVER_JOB (eval-client: namespace/id to cancel).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T_START = time.monotonic()
OUT = Path("/wf/out")
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
LORA_NAME = "wallfacer"
PORT = 8000
MAX_MODEL_LEN = 32768
REQUEST_TIMEOUT_S = 1800
VLLM_PATCHES_PATH = "/opt/vllm_patches:/opt/nccl_compat"  # the vLLM image's own PYTHONPATH (image config Env)
WORKSPACE = Path("/workspace")
TEMPLATE = "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)
# tilelang on the hopper image as wallfacer/launch/job_train.sh installs it: --no-deps plus the two deps the image lacks,
# so the image's torch, triton, NCCL and cuBLAS stay (checked below).
TILELANG = ["tilelang==0.1.16", "z3-solver==4.15.4.0", "cloudpickle==3.1.3"]
PINNED = ("torch", "triton", "nvidia-nccl-cu13", "nvidia-cublas")


def log(msg: str) -> None:
    print(f"[wf {time.monotonic() - T_START:7.1f}s] {msg}", flush=True)  # noqa: T201 - the job log


def deadline_s() -> float:
    return float(os.environ["WF_DEADLINE_S"])


def fetch_inputs() -> Path:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - image package

    prefix = os.environ["WF_PREFIX"]
    root = snapshot_download(
        repo_id=os.environ["WF_REPO"],
        repo_type="dataset",
        revision=os.environ["WF_INPUTS_REV"],
        allow_patterns=[f"{prefix}/inputs/*"],
        local_dir="/wf/dl",
    )
    inputs = Path(root) / prefix / "inputs"
    log(f"inputs at {os.environ['WF_INPUTS_REV'][:12]}: {sorted(p.name for p in inputs.iterdir())}")
    return inputs


def upload_outputs(role: str) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    path = f"{os.environ['WF_PREFIX']}/outputs/{role}"
    try:
        commit = HfApi().upload_folder(
            repo_id=os.environ["WF_REPO"],
            repo_type="dataset",
            folder_path=str(OUT),
            path_in_repo=path,
            commit_message=f"{role} outputs for {os.environ['WF_PREFIX']}",
        )
        log(f"uploaded {sorted(p.name for p in OUT.iterdir())} to {path} ({commit.oid[:12]})")
    except Exception as e:  # noqa: BLE001 - the log is all that is left
        log(f"OUTPUT UPLOAD FAILED: {type(e).__name__}: {e}")
        raise


def vllm_command(template: Path, adapter: Path | None) -> tuple[list[str], str]:
    """modal_eval.py / modal_branch_sample.py's `vllm serve` line (API key from VLLM_API_KEY, never on argv), and the
    served model name."""
    cmd = [
        "vllm", "serve", BASE_MODEL, "--port", str(PORT), "--max-model-len", str(MAX_MODEL_LEN),
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
        "--chat-template", str(template), "--enable-prefix-caching", "--moe-backend", "triton",
    ]  # fmt: skip
    if adapter is None:
        return cmd, BASE_MODEL
    return [*cmd, "--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{LORA_NAME}={adapter}"], LORA_NAME


def vllm_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": VLLM_PATCHES_PATH, "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}


def counters(base: str, api_key: str) -> dict[str, float]:
    """Sum of vLLM's prompt and generation token counters (all label sets) from /metrics."""
    req = urllib.request.Request(f"{base}/metrics", headers={"Authorization": f"Bearer {api_key}"})
    text = urllib.request.urlopen(req, timeout=10).read().decode()
    out = {"prompt_tokens": 0.0, "generation_tokens": 0.0}
    for line in text.splitlines():
        for key in out:
            if line.startswith(f"vllm:{key}_total"):
                out[key] += float(line.rsplit(maxsplit=1)[1])
    return out


def wait_healthy(base: str, dead, until_s: float) -> None:  # noqa: ANN001 - () -> reason the server is gone, or None
    while True:
        if reason := dead():
            raise RuntimeError(reason)
        try:
            urllib.request.urlopen(f"{base}/health", timeout=5)
            return
        except OSError:
            if time.monotonic() - T_START > until_s:
                raise RuntimeError(f"vLLM not healthy after {until_s:.0f} s") from None
            time.sleep(5)


def server_job_gone():  # noqa: ANN201
    """For the eval client: a check that the serve job (WF_SERVER_JOB) has ended, polled at most every 30 s, so a
    crashed server does not leave the client waiting out its deadline."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    namespace, job_id = os.environ["WF_SERVER_JOB"].split("/")
    last = [0.0]

    def gone() -> str | None:
        if time.monotonic() - last[0] < 30:
            return None
        last[0] = time.monotonic()
        try:
            stage = HfApi().inspect_job(job_id=job_id, namespace=namespace).status.stage
        except Exception as e:  # noqa: BLE001 - keep waiting on /health; the deadline still holds
            log(f"server status unknown ({type(e).__name__}: {e})")
            return None
        return f"the serve job ended ({stage})" if stage in ("COMPLETED", "CANCELED", "ERROR", "DELETED") else None

    return gone


def assistant_message(choice: dict) -> dict:
    """A chat choice as the trajectories store an assistant turn (modal_branch_sample.assistant_message)."""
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


def request_payload(request: dict, served: str, k: int) -> dict:
    """The rollout's chat request for the decision turn with n=K and no seed (modal_branch_sample.request_payload)."""
    return {
        "model": served,
        "messages": request["messages"],
        "tools": request["tools"],
        "n": k,
        "return_token_ids": True,
        **request["sampling"],
    }


def sample(inputs: Path, job: dict) -> None:
    import secrets  # noqa: PLC0415

    api_key = secrets.token_urlsafe(24)
    adapter = inputs / "adapter" if job["lora"] else None
    cmd, served = vllm_command(inputs / "template.jinja", adapter)
    base = f"http://127.0.0.1:{PORT}"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    k, stop_at = job["k"], deadline_s()
    log_path = Path("/tmp/vllm.log")
    log(f"vllm serve {served}; K={k}; no new request after {stop_at:.0f} s")
    with log_path.open("w") as vlog:
        server = subprocess.Popen(
            cmd, stdout=vlog, stderr=subprocess.STDOUT, env={**vllm_env(), "VLLM_API_KEY": api_key}
        )

    def one(request: dict) -> dict:
        if time.monotonic() - T_START > stop_at:
            return {"id": request["id"], "error": "not sent: past the deadline"}
        body = json.dumps(request_payload(request, served, k)).encode()
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers=headers)
        try:
            reply = json.loads(urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S).read())
        except Exception as e:  # noqa: BLE001 - recorded per request
            detail = e.read().decode()[:2000] if hasattr(e, "read") else ""
            return {"id": request["id"], "error": f"{type(e).__name__}: {e} {detail}".strip()}
        choices = [
            {
                "message": assistant_message(c),
                "finish_reason": c.get("finish_reason"),
                "tokens": len(c["token_ids"]) if c.get("token_ids") is not None else None,
            }
            for c in sorted(reply.get("choices") or [], key=lambda c: c.get("index", 0))
        ]
        return {"id": request["id"], "choices": choices}

    requests = [json.loads(line) for line in (inputs / "requests.jsonl").read_text().splitlines() if line.strip()]
    try:
        wait_healthy(base, lambda: "vllm serve exited" if server.poll() is not None else None, stop_at)
        load_s = time.monotonic() - T_START
        log(f"server healthy; sampling {len(requests)} requests x {k}")
        before = counters(base, api_key)
        t_sample = time.monotonic()
        with ThreadPoolExecutor(job["max_workers"]) as pool:
            records = list(pool.map(one, requests))
        sample_s = time.monotonic() - t_sample
        after = counters(base, api_key)
        gen = after["generation_tokens"] - before["generation_tokens"]
        (OUT / "completions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        metrics = {
            "model_load_s": round(load_s, 1),
            "sample_wall_s": round(sample_s, 1),
            "requests": len(requests),
            "failed_requests": sum("error" in r for r in records),
            "completions": sum(len(r.get("choices") or []) for r in records),
            "k": k,
            "max_workers": job["max_workers"],
            "generation_tokens": gen,
            "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
            "generation_tok_per_s": round(gen / sample_s, 1),
        }
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
        log(json.dumps(metrics))
    except Exception as e:  # noqa: BLE001 - reported through FAILED
        (OUT / "FAILED").write_text(f"{type(e).__name__}: {e}")
        log(f"FAILED: {e}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        (OUT / "vllm.log").write_bytes(log_path.read_bytes()[-200_000:].replace(api_key.encode(), b"***"))


def _pinned_versions() -> str:
    import importlib.metadata as m  # noqa: PLC0415

    return " ".join(f"{p}={m.version(p)}" for p in PINNED)


def train(inputs: Path, job: dict) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    before = _pinned_versions()
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", *TILELANG], check=True)
    if (after := _pinned_versions()) != before:
        raise SystemExit(f"tilelang install changed the image: {before} -> {after}")
    for mod in ("tilelang", "flash_attn", "causal_conv1d", "fla"):  # smoke fixes: report what the image carries
        probe = subprocess.run([sys.executable, "-c", f"import {mod}; print({mod}.__version__)"], capture_output=True)
        log(f"preflight {mod}: {probe.stdout.decode().strip() or 'NOT importable'}")
    config = WORKSPACE / job["config"]
    for src, dest in (
        (inputs / "rows.jsonl", WORKSPACE / "rft" / "rows.jsonl"),
        (inputs / "config.yaml", config),
        (inputs / "template.jinja", WORKSPACE / TEMPLATE),
    ):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    cmd = ["torchrun", "--nproc_per_node=1", "scripts/training/grpo/offline.py", str(config), *job["overrides"]]
    stop_at, log_path = deadline_s(), OUT / "offline-grpo.log"
    t0 = time.monotonic()
    log(f"{' '.join(cmd)}; stopped at {stop_at:.0f} s")
    failed = None
    with log_path.open("w") as tlog:
        proc = subprocess.Popen(cmd, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)  # noqa: T201 - the job log
            tlog.write(line)
            if time.monotonic() - T_START > stop_at:
                proc.terminate()
                failed = f"stopped at the {stop_at:.0f} s deadline"
                break
        code = proc.wait()
    if code != 0 and failed is None:
        failed = f"offline.py exited {code}"
    wall_s = time.monotonic() - t0
    out_dir = Path(job["output_dir"])
    checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter = None
    if checkpoints:
        last, staged = checkpoints[-1], Path("/wf/adapter")
        staged.mkdir(parents=True, exist_ok=True)
        for name in ADAPTER_FILES:
            if (last / name).is_file():
                shutil.copyfile(last / name, staged / name)
        if (last / "trainer_state.json").is_file():
            shutil.copyfile(last / "trainer_state.json", OUT / "trainer_state.json")
        if (staged / "adapter_model.safetensors").is_file():
            commit = HfApi().upload_folder(
                repo_id=job["adapter_repo"],
                repo_type="model",
                folder_path=str(staged),
                path_in_repo=job["label"],
                commit_message=f"Route C offline GRPO adapter {job['label']} ({last.name})",
            )
            adapter = {"repo": job["adapter_repo"], "path": job["label"], "revision": commit.oid}
            log(f"adapter {last.name} -> {job['adapter_repo']}/{job['label']} ({commit.oid[:12]})")
    elif failed is None:
        failed = "no checkpoint was saved"
    if failed:
        (OUT / "FAILED").write_text(failed)
    (OUT / "metrics.json").write_text(
        json.dumps(
            {
                "offline_grpo_wall_s": round(wall_s, 1),
                "checkpoint": checkpoints[-1].name if checkpoints else None,
                "adapter": adapter,
            },
            indent=2,
        )
    )


def serve(inputs: Path, job: dict) -> None:
    adapter = inputs / "adapter" if job["lora"] else None
    cmd, served = vllm_command(inputs / "template.jinja", adapter)
    log(f"vllm serve {served} on :{PORT} for the eval client")
    os.execvpe(cmd[0], cmd, vllm_env())


def cancel_server() -> None:
    ref = os.environ.get("WF_SERVER_JOB")
    if not ref:
        return
    from huggingface_hub import HfApi  # noqa: PLC0415 - image package

    namespace, job_id = ref.split("/")
    try:
        HfApi().cancel_job(job_id=job_id, namespace=namespace)
        log(f"cancelled server job {ref}")
    except Exception as e:  # noqa: BLE001 - the server's own --timeout still holds
        log(f"server cancel failed ({type(e).__name__}: {e}); run: hf jobs cancel {ref}")


def eval_client(inputs: Path, job: dict) -> None:
    api_key = os.environ["VLLM_API_KEY"]
    base = f"http://{os.environ.get('HF_NETWORK_GROUP_PREFIX', '')}vllm:{PORT}"
    subprocess.run(["tar", "-x", "-C", str(WORKSPACE), "-f", str(inputs / "code.tar")], check=True)
    data = Path("/wfdata")
    data.mkdir(parents=True, exist_ok=True)
    for src in (inputs / "data").iterdir():
        shutil.copyfile(src, data / src.name)
    stop_at = deadline_s()
    try:
        log(f"waiting for {base}/health")
        wait_healthy(base, server_job_gone(), stop_at)
        load_s = time.monotonic() - T_START
        before = counters(base, api_key)
        t_eval = time.monotonic()
        for run in job["runs"]:
            name = run["name"]
            cmd = [
                "python", "wallfacer/eval.py", "--model", job["served"], "--seed", str(run["seed"]),
                "--base_url", f"{base}/v1", "--split", job["split"], "--dataset", run["file"],
                "--num_rows", str(run["rows"]), "--api_key", api_key, "--training_config", job["training_config"],
                "--output_path", str(OUT / f"{name}.json"), "--save_trajectories",
                str(OUT / f"{name}.trajectories.jsonl"), "--max_workers", str(job["max_workers"]),
                "--num_samples", str(run["samples"]),
            ]  # fmt: skip
            if Path(run["file"]).name != f"{job['split']}.jsonl":
                cmd += ["--allow_unfrozen", "--unseeded"]
            log(f"{name}: {run['rows']} rows x {run['samples']} samples, seed {run['seed']}")
            left = stop_at - (time.monotonic() - T_START)
            try:
                res = subprocess.run(cmd, cwd=WORKSPACE, capture_output=True, text=True, timeout=max(left, 1))
                code, text = res.returncode, res.stdout + res.stderr
            except subprocess.TimeoutExpired as e:
                code, text = "deadline", f"{e.stdout or ''}{e.stderr or ''}"
            (OUT / f"{name}.log").write_text(str(text).replace(api_key, "***"))
            if code != 0:
                (OUT / f"{name}.FAILED").write_text(str(code))
                break
        eval_s = time.monotonic() - t_eval
        after = counters(base, api_key)
        gen = after["generation_tokens"] - before["generation_tokens"]
        episodes = sum(run["rows"] * run["samples"] for run in job["runs"])
        metrics = {
            "model_load_s": round(load_s, 1),  # client start to /health: covers the server's load from both pulls
            "eval_wall_s": round(eval_s, 1),
            "episodes": episodes,
            "max_workers": job["max_workers"],
            "wall_s_per_episode": round(eval_s / episodes, 2),
            "generation_tokens": gen,
            "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
            "generation_tok_per_s": round(gen / eval_s, 1),
            "client_wall_s": round(time.monotonic() - T_START, 1),
        }
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
        log(json.dumps(metrics))
    except Exception as e:  # noqa: BLE001 - reported through FAILED
        (OUT / "FAILED").write_text(f"{type(e).__name__}: {e}")
        log(f"FAILED: {e}")


ROLES = {"sample": sample, "train": train, "serve": serve, "eval-client": eval_client}


def main() -> None:
    role = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        inputs = fetch_inputs()
        job = json.loads((inputs / "job.json").read_text())
        ROLES[role](inputs, job)
    except BaseException as e:
        (OUT / "FAILED").write_text(f"{type(e).__name__}: {e}")
        raise
    finally:
        try:
            upload_outputs(role)  # serve only gets here when its setup failed: vllm serve replaces the process
        finally:
            if role == "eval-client":
                cancel_server()
    if (OUT / "FAILED").exists():
        raise SystemExit(f"{role} failed: {(OUT / 'FAILED').read_text()}")


if __name__ == "__main__":
    main()
