"""Score a model on Wallfacer: ONE command, run inside the Halo image (finetune.eval_command).

    python wallfacer/eval.py --model <hub-id-or-served-name> --seed 0 [--base_url URL] [--split test]
    VLLM_SERVER_URL=http://vllm:8000 python -m wallfacer.eval --model <served-name> --seed 0 [...]

It registers environment_type "wallfacer" and runs Halo's own eval CLI (scripts/environments/inference/eval_env.py,
its main()), so the episode loop, the reply parsing, the report (success@k from outcome/solve_rate) and the
trajectory files are Halo's.

- Episodes: the frozen split file (default: Panel T, `test.jsonl`, 200 rows). --dataset is a local .jsonl or a Hub
  dataset id holding `<split>.jsonl`; without it the file is read from $WALLFACER_DATA (default
  ~/.cache/wallfacer/data). Its sha256 must match wallfacer/data/SHA256SUMS, or the command refuses to run, so
  every run scores the same episodes as the published eval_data. --allow_unfrozen scores another file anyway.
- Seed: --seed is the sampling seed, sent as "seed" in every request body through HALO_EVAL_EXTRA_BODY
  (agent-docs/reference/configuration-reference.md). It does not change the episodes. A fixed request seed makes
  the --num_samples copies of a row identical (same prompt, same seed), so --unseeded leaves it out of the body and
  each request samples freshly (RFT rollouts with --num_samples K > 1).
- Endpoint, first found: --base_url (any OpenAI-compatible server: OpenRouter, a vLLM server); else $VLLM_SERVER_URL,
  the root of a vLLM server someone else runs (http://host:8000; /v1 is added); else a server already running at
  http://localhost:8000, the port of the submission's vLLM launch line (serve_flags.probe_local: /v1, then the root,
  used if it lists --model; a server there that refuses VLLM_API_KEY or lists only other names stops the eval), which
  is how the judges' rerun serves the model. If nothing answers there yet and this image has no `vllm`, or a vLLM
  server process already runs on this host (serve_flags.vllm_server_running, /proc), the eval waits for
  localhost:8000 as for $VLLM_SERVER_URL below rather than start a second server. Only with `vllm` here and no vLLM
  server process is the model served locally with `vllm serve` (the Halo vLLM image has vLLM, the training image
  does not; the server gets the same seed and is stopped at exit). On $VLLM_SERVER_URL (and localhost:8000) the eval
  first waits up to SERVE_READY_TIMEOUT_S (30 min) for the server to list --model in /v1/models and stops if it
  serves only other names, so a loading server or a wrong name costs no episodes. --model is the name the
  server serves: the Hub id for a base model, the --lora-modules NAME for an adapter. VLLM_API_KEY is sent if the
  server has a key.
  OPENROUTER_API_KEY is read from the environment or the repo's .env for an openrouter.ai URL and is never printed.

Every flag this wrapper does not know is passed on to eval_env.py unchanged (for example --num_samples 8,
--training_config wallfacer/configs/wallfacer-gptoss20b.yaml, --save_trajectories /tmp/eval.jsonl).

--save_reasoning (off by default, so the scored eval writes Halo's own trajectory records) keeps each assistant
turn's reasoning in the trajectory file as `reasoning_content`, which RFT Stage B (wallfacer/rft/to_sft.py) trains on.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

import wallfacer.env  # noqa: F401  registers "wallfacer" before eval_env resolves --env_type
from scripts.environments.inference.eval_env import main as eval_env_main
from wallfacer import generate
from wallfacer.gate0 import read_env_key
from wallfacer.serve_flags import (
    LOCAL_SERVER,
    SERVE_ENV,
    SERVER_URL_ENV,
    endpoint_key,
    env_base_url,
    probe_local,
    serve_flags,
    vllm_server_running,
    wait_served,
)

REPO = Path(__file__).resolve().parents[1]
SERVE_PORT = 8765
SERVE_READY_TIMEOUT_S = 1800


def _parse() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Served model name, or the Hub id to serve locally.")
    p.add_argument("--seed", type=int, default=0, help="Sampling seed (request body 'seed').")
    p.add_argument("--unseeded", action="store_true", help="Send no request seed, so --num_samples copies differ.")
    p.add_argument(
        "--base_url", default=None, help=f"OpenAI-compatible endpoint; default ${SERVER_URL_ENV}, else serve locally."
    )
    p.add_argument("--split", default="test", choices=generate.SPLITS, help="Episode split.")
    p.add_argument("--dataset", default=None, help="Hub id or .jsonl; default: the frozen <split>.jsonl.")
    p.add_argument("--num_rows", type=int, default=200, help="Rows to score (eval_env --num_examples).")
    p.add_argument("--allow_unfrozen", action="store_true", help="Score a file missing from SHA256SUMS.")
    p.add_argument("--served_model_name", default=None, help="Name the local server serves --model under.")
    p.add_argument("--serve_args", default="", help="Extra `vllm serve` arguments for the local server.")
    p.add_argument(
        "--save_reasoning", action="store_true", help="Keep each assistant turn's reasoning in --save_trajectories."
    )
    return p.parse_known_args()


def _frozen_file(split: str, dataset: str | None, allow_unfrozen: bool) -> str:
    """Local path of the episode file, checked against wallfacer/data/SHA256SUMS (generate.check_frozen)."""
    name = f"{split}.jsonl"
    if dataset is None:
        path = Path(os.environ.get("WALLFACER_DATA", "~/.cache/wallfacer/data")).expanduser() / name
    elif Path(dataset).is_file():
        path = Path(dataset)
        name = path.name
    else:
        path = Path(hf_hub_download(repo_id=dataset, filename=name, repo_type="dataset"))
    if not path.is_file():
        raise SystemExit(f"no episode file at {path}: pass --dataset (a Hub id or a local .jsonl)")
    try:
        generate.check_frozen(path, name)
    except ValueError as e:
        if not (allow_unfrozen and name not in generate.read_sums()):
            raise SystemExit(f"refusing to run: {e}") from None
        print(f"warning: {e}; its scores are not comparable with the frozen panel")  # noqa: T201
    return str(path)


def _serve(model: str, name: str, seed: int, extra: str, log_path: Path) -> subprocess.Popen:
    vllm = shutil.which("vllm")
    if vllm is None:  # main() never gets here without vllm; a direct caller gets a clear stop
        raise SystemExit(f"no `vllm` in this image to serve {model!r}: run this in Halo's vLLM image.")
    flags = serve_flags(model)
    cmd = [vllm, "serve", model, "--served-model-name", name, "--port", str(SERVE_PORT), "--seed", str(seed)]
    cmd += ["--enable-auto-tool-choice", *flags, *extra.split()]
    log = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**SERVE_ENV, **os.environ})
    deadline = time.monotonic() + SERVE_READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"vllm serve exited with {proc.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SERVE_PORT}/v1/models", timeout=5):
                return proc
        except OSError:
            time.sleep(5)
    proc.terminate()
    raise SystemExit(f"vllm serve was not ready after {SERVE_READY_TIMEOUT_S}s; see {log_path}")


def _save_reasoning() -> None:
    """Wrap Halo's per-message trajectory serializer so an assistant turn's record also carries its reasoning, under
    the key the chat templates read. Raises if the symbol is gone, rather than silently saving none."""
    from halo.environments.rollouts import eval_runner  # noqa: PLC0415  only patched under --save_reasoning

    serialize = getattr(eval_runner, "_serialized_message", None)
    if not callable(serialize):
        raise SystemExit(
            "--save_reasoning: halo.environments.rollouts.eval_runner._serialized_message is missing in this Halo; "
            "update the wrapper in wallfacer/eval.py before rolling out for RFT."
        )

    def with_reasoning(message):  # noqa: ANN001, ANN202  Halo's Message
        record = serialize(message)
        if message.thinking:
            record["reasoning_content"] = message.thinking
        return record

    eval_runner._serialized_message = with_reasoning


def main() -> None:
    args, passthrough = _parse()
    with tempfile.TemporaryDirectory(prefix="wallfacer-eval-") as tmp_dir:
        tmp = Path(tmp_dir)
        dataset = _frozen_file(args.split, args.dataset, args.allow_unfrozen)
        server = None
        model, base_url = args.model, args.base_url
        if base_url is None and (base_url := env_base_url()) is not None:
            print(f"endpoint: {base_url} (${SERVER_URL_ENV}), model {model!r}")  # noqa: T201
            wait_served(base_url, model, endpoint_key(passthrough), SERVE_READY_TIMEOUT_S)
        if base_url is None and (base_url := probe_local(model)) is not None:
            print(f"endpoint: {base_url} (found at {LOCAL_SERVER}), model {model!r}")  # noqa: T201
        if base_url is None and (shutil.which("vllm") is None or vllm_server_running()):
            # No vLLM here, or a vLLM server on this host that is still loading: wait for it, never start a second.
            base_url = f"{LOCAL_SERVER}/v1"
            print(f"endpoint: waiting for {base_url} (no server answered yet), model {model!r}")  # noqa: T201
            hint = f"; set ${SERVER_URL_ENV} to the server serving {model!r}"
            wait_served(base_url, model, endpoint_key(passthrough), SERVE_READY_TIMEOUT_S, hint)
        if base_url is None:
            model = args.served_model_name or args.model
            server = _serve(args.model, model, args.seed, args.serve_args, tmp / "vllm.log")
            base_url = f"http://127.0.0.1:{SERVE_PORT}/v1"
        body = json.loads(os.environ.get("HALO_EVAL_EXTRA_BODY") or "{}")
        if not args.unseeded:
            os.environ["HALO_EVAL_EXTRA_BODY"] = json.dumps({**body, "seed": args.seed})
        argv = ["eval_env.py", "--env_type", "wallfacer", "--dataset", dataset, "--split", args.split]
        argv += ["--base_url", base_url, "--model", model, "--context_fields", "domain", "--group_by", "domain"]
        argv += ["--num_examples", str(args.num_rows)]
        if "openrouter.ai" in base_url and "--api_key" not in passthrough:
            key = read_env_key("OPENROUTER_API_KEY")
            if key:
                argv += ["--api_key", key]
        if args.save_reasoning:
            _save_reasoning()
        sys.argv = argv + passthrough  # later flags win, so a passed --num_examples overrides the default above
        try:
            eval_env_main()
        finally:
            if server is not None:
                server.terminate()
                server.wait(timeout=60)


if __name__ == "__main__":
    main()
