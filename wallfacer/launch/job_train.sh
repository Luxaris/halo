#!/usr/bin/env bash
# Trainer entrypoint inside the Halo hopper image, from the repo root (/workspace), on HF Jobs and on Brev alike:
#
#   bash wallfacer/launch/job_train.sh CONFIG OUTPUT_DIR SERVER_URL DATA_SRC
#
# 1. builds the save_to_disk dataset the config names (/wfdata/wallfacer-env) from DATA_SRC/{train,dev}.jsonl;
# 2. waits for the vLLM server's /health (a 35B load takes 10 to 20 min; the trainer's own probe gives up at 180 s);
# 3. runs wallfacer/train.py with --rollout_server_url=SERVER_URL and --output_dir=OUTPUT_DIR.
# On exit, if WF_SERVER_JOB names the HF server job (namespace/id), it cancels that job so the server stops billing
# when training ends or fails.
set -euo pipefail
[[ $# -eq 4 ]] || { sed -n '2,10p' "$0"; exit 2; }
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
python wallfacer/launch/prepare_data.py --src "$data_src" --out /wfdata/wallfacer-env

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

torchrun --nproc_per_node=1 wallfacer/train.py "$config" \
  --rollout_server_url="$server_url" --output_dir="$output_dir"
