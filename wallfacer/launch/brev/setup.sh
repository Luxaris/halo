#!/usr/bin/env bash
# One-time setup of a fresh 2-GPU Brev VM for Wallfacer (2x H200; 2x H100 80GB cannot hold the 35B's ~67 GB of bf16
# weights plus KV cache or training state, see README.md). Run on the VM:
#
#   HF_TOKEN=... bash setup.sh <rev> [scratch_dir]
#
# <rev> is the stage revision `wallfacer/launch/hf_jobs.sh stage --go` synced to hf://buckets/$WF_BUCKET/stage/<rev>
# (repo.tar = the whole repo at <rev>, data/ = train.jsonl + dev.jsonl). scratch_dir (default /ephemeral/wallfacer,
# else ~/wallfacer-scratch) holds the repo, the stage, the HF cache and the checkpoints; it needs about 200 GB.
# The script: checks the GPUs and docker compose, reserves the weight-sync port, installs the hf CLI, pulls the stage,
# extracts the repo, and pulls both Halo images. It spends nothing beyond the VM's own clock.
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '2,11p' "$0"; exit 2; }
rev=$1
default_scratch=/ephemeral/wallfacer
[[ -w /ephemeral ]] || default_scratch=$HOME/wallfacer-scratch
scratch=${2:-$default_scratch}
bucket=${WF_BUCKET:-Brownian/wallfacer-runs}
: "${HF_TOKEN:?export HF_TOKEN (read access to the private bucket)}"

nvidia-smi --query-gpu=index,name,memory.total --format=csv
gpus=$(nvidia-smi -L | wc -l)
((gpus >= 2)) || { echo "need 2 GPUs, found $gpus" >&2; exit 1; }
docker compose version

# The trainer binds the weight-sync port 51216 (rollout_group_port), inside Linux's ephemeral range
# (human-docs/troubleshooting.md): reserve it so no outgoing connection takes it first.
sudo sysctl -w net.ipv4.ip_local_reserved_ports=51216

python3 -m pip install --user -q "huggingface_hub>=2.5"
export PATH=$HOME/.local/bin:$PATH
mkdir -p "$scratch/stage/$rev" "$scratch/repo" "$scratch/hf" "$scratch/runs"
hf buckets sync "hf://buckets/$bucket/stage/$rev" "$scratch/stage/$rev"
tar -xf "$scratch/stage/$rev/repo.tar" -C "$scratch/repo"

docker pull public.ecr.aws/whitecircle/halo:hopper-1.3.0
docker pull public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
echo "ready: bash $scratch/repo/wallfacer/launch/brev/run.sh {smoke|main} $rev $scratch"
