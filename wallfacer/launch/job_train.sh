#!/usr/bin/env bash
# Trainer entrypoint inside the Halo hopper image, from the repo root (/workspace), on HF Jobs and on Brev alike:
#
#   bash wallfacer/launch/job_train.sh CONFIG OUTPUT_DIR SERVER_URL DATA_SRC
#
# 1. installs tilelang 0.1.16 on the image's Python, keeping its torch, triton, NCCL and cuBLAS (see below);
# 2. builds the save_to_disk dataset the config names (/wfdata/wallfacer-env) from DATA_SRC/{train,dev}.jsonl, or
#    with WF_TRAIN_FILE and WF_TRAIN_SHA256 set, from that file of fresh train rows and DATA_SRC/dev.jsonl;
# 3. waits for the vLLM server's /health (a 35B load takes 10 to 20 min; the trainer's own probe gives up at 180 s);
# 4. runs wallfacer/train.py with --rollout_server_url=SERVER_URL and --output_dir=OUTPUT_DIR.
# On exit, if WF_SERVER_JOB names the HF server job (namespace/id), it cancels that job so the server stops billing
# when training ends or fails.
set -euo pipefail
[[ $# -eq 4 ]] || { sed -n '2,11p' "$0"; exit 2; }
config=$1 output_dir=$2 server_url=$3 data_src=$4

cancel_server() {
  [[ -n "${WF_SERVER_JOB:-}" ]] || return 0
  echo "cancelling server job $WF_SERVER_JOB"
  python -c 'import os
from huggingface_hub import HfApi
ns, job = os.environ["WF_SERVER_JOB"].split("/")
HfApi().cancel_job(job_id=job, namespace=ns)' || echo "server cancel failed; run: hf jobs cancel $WF_SERVER_JOB"
}
trap cancel_server EXIT

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# The image's triton 3.6.0 + fla 0.6.0 refuse Qwen3.6's gated delta rule backward on Hopper (fla #640); with tilelang
# installed fla routes chunk_bwd_dqkwg to it (modal_sft.py does the same; wallfacer/upstream/04-*.md). A plain
# install would also swap the image's NCCL 2.31.2 for 2.28.9 and its cuBLAS for 13.1 (tilelang's pins), and the
# trainer's NCCL weight sync talks to the vLLM image's NCCL, so tilelang goes in with --no-deps, plus the two deps
# the image lacks at the versions the Modal probe resolved. The check refuses any change to those packages.
pinned='import importlib.metadata as m
print(" ".join(f"{p}={m.version(p)}" for p in ("torch", "triton", "nvidia-nccl-cu13", "nvidia-cublas")))'
before=$(python -c "$pinned")
python -m pip install --no-cache-dir --no-deps tilelang==0.1.16 z3-solver==4.15.4.0 cloudpickle==3.1.3
after=$(python -c "$pinned")
[[ $before == "$after" ]] || { echo "tilelang install changed the image: $before -> $after" >&2; exit 1; }
python -c 'import tilelang; print("tilelang", tilelang.__version__)'

fresh=()
[[ -n "${WF_TRAIN_FILE:-}" ]] && fresh=(--train-file "$WF_TRAIN_FILE" --train-sha256 "${WF_TRAIN_SHA256:?set WF_TRAIN_SHA256}")
python wallfacer/launch/prepare_data.py --src "$data_src" --out /wfdata/wallfacer-env "${fresh[@]}"

echo "waiting for $server_url/health"
python -c 'import sys, time, urllib.request
url, deadline = sys.argv[1] + "/health", time.monotonic() + 2700
while True:
    try:
        urllib.request.urlopen(url, timeout=10)
        break
    except OSError:
        if time.monotonic() > deadline:
            sys.exit("vLLM server not healthy after 45 min")
        time.sleep(15)
print("server healthy")' "$server_url"

# WF_TRAIN_ARGS: extra overrides (e.g. --max_steps=48 --resume_from_checkpoint=true), split on spaces.
# shellcheck disable=SC2086
torchrun --nproc_per_node=1 wallfacer/train.py "$config" \
  --rollout_server_url="$server_url" --output_dir="$output_dir" ${WF_TRAIN_ARGS:-}
