#!/usr/bin/env bash
# Wallfacer on Hugging Face Jobs: the documented two-job network group (human-docs/huggingface-jobs.md, "Online GRPO
# in a network group"), one h200 vLLM server plus one h200 trainer.
#
#   wallfacer/launch/hf_jobs.sh {stage|probe|smoke|main|cancel-all} [--dry-run|--go]
#
#   stage       git archive of HEAD (code.tar: wallfacer/ + the Qwen3.6 chat template, for HF Jobs; repo.tar: the whole
#               tree, for Brev) and train.jsonl + dev.jsonl, checked against wallfacer/data/SHA256SUMS, into
#               ~/.cache/wallfacer/stage/<rev>, then ONE `hf buckets sync`
#               to hf://buckets/$WF_BUCKET/stage/<rev>. test.jsonl is never staged.
#   probe       the $0.0002 cpu-basic echo job (Jobs need a Pro/Team/Enterprise plan with compute billing).
#   smoke       Phase 1b: wallfacer-qwen36-35b-a3b-smoke.yaml, cap $15 -> --timeout 90m on each job.
#   main        Phase 4 EP1: wallfacer-qwen36-35b-a3b.yaml, cap $90 -> --timeout 540m on each job.
#   cancel-all  cancel every running or scheduling job labelled project=wallfacer.
#
# --dry-run (the default) prints the exact commands; --go runs them. Timeouts come from the $ cap at $5/h per H200:
# minutes = cap * 60 / (5 * 2 GPUs). Override the cap with WF_CAP_USD. Other knobs (env): WF_BUCKET
# (Brownian/wallfacer-runs), WF_NAMESPACE (org-billed credits), WF_REV (staged revision, default HEAD), WF_HF (the hf
# binary; needs --network-group: huggingface_hub 2.5.0 has it, 1.30.0 does not), WALLFACER_DATA (~/.cache/wallfacer/data).
# Secrets: HF_TOKEN from `hf auth login`, WANDB_API_KEY from the environment; both go in by name through --secrets.
set -euo pipefail

usage() { sed -n '2,20p' "$0"; exit 2; }
[[ $# -ge 1 ]] || usage
cmd=$1
shift
go=0
for arg in "$@"; do
  case $arg in
    --go) go=1 ;;
    --dry-run) go=0 ;;
    *) usage ;;
  esac
done

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
HF=${WF_HF:-hf}
BUCKET=${WF_BUCKET:-Brownian/wallfacer-runs}
REV=${WF_REV:-$(git -C "$REPO" rev-parse --short=12 HEAD)}
DATA=${WALLFACER_DATA:-$HOME/.cache/wallfacer/data}
STAGE=$HOME/.cache/wallfacer/stage/$REV
TEMPLATE=jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
MODEL=Qwen/Qwen3.6-35B-A3B
USD_PER_GPU_HOUR=5
NS=()
[[ -n "${WF_NAMESPACE:-}" ]] && NS=(--namespace "$WF_NAMESPACE")

# Print a command, shell-quoted so it can be pasted; under --go also run it.
run() {
  local out="+" a
  for a in "$@"; do
    if [[ $a =~ ^[A-Za-z0-9_./:=,@%+-]+$ ]]; then out+=" $a"; else out+=" ${a@Q}"; fi
  done
  echo "$out"
  if ((go)); then "$@"; fi
}

need_network_group() {
  "$HF" jobs run --help | grep -q -- --network-group && return 0
  echo "$HF lacks --network-group: pip install -U 'huggingface_hub>=2.5' (or set WF_HF)" >&2
  if ((go)); then exit 1; fi
}

stage() {
  if ((go)) && [[ -n "$(git -C "$REPO" status --porcelain -- wallfacer/launch wallfacer/configs wallfacer/data)" ]]; then
    echo "wallfacer/launch, configs or data have uncommitted changes; the stage is HEAD ($REV), commit first" >&2
    exit 1
  fi
  run mkdir -p "$STAGE/data" "$STAGE/jinja"
  run git -C "$REPO" archive --format=tar -o "$STAGE/code.tar" "$REV" wallfacer "$TEMPLATE"
  run git -C "$REPO" archive --format=tar -o "$STAGE/repo.tar" "$REV"
  run cp "$DATA/train.jsonl" "$DATA/dev.jsonl" "$STAGE/data/"
  run cp "$REPO/$TEMPLATE" "$STAGE/jinja/"
  echo "+ (cd $STAGE/data && git show $REV:wallfacer/data/SHA256SUMS | grep -E ' (train|dev)\.jsonl$' | sha256sum -c)"
  if ((go)); then
    (cd "$STAGE/data" && git -C "$REPO" show "$REV:wallfacer/data/SHA256SUMS" |
      grep -E ' (train|dev)\.jsonl$' | sha256sum -c)
  fi
  run "$HF" buckets sync "$STAGE" "hf://buckets/$BUCKET/stage/$REV"
}

probe() {
  run "$HF" jobs run "${NS[@]}" --name wallfacer-probe --flavor cpu-basic --timeout 5m \
    --label project=wallfacer --label phase=probe python:3.12 -- echo ok
}

# launch PHASE CONFIG CAP_USD
launch() {
  local phase=$1 config=$2 cap=${WF_CAP_USD:-$3}
  local minutes=$((cap * 60 / (USD_PER_GPU_HOUR * 2)))
  local run_id group server_id
  run_id=wallfacer-$phase-$(date -u +%m%d-%H%M)
  group=$run_id
  local labels=(--label project=wallfacer --label "phase=$phase" --label "run=$run_id" --label "rev=$REV")
  need_network_group
  echo "# $phase: cap \$$cap at \$$USD_PER_GPU_HOUR/h x 2 H200 -> --timeout ${minutes}m per job; stage $REV"
  if ((go)); then
    "$HF" buckets list "$BUCKET/stage/$REV" >/dev/null 2>&1 ||
      echo "warning: could not list hf://buckets/$BUCKET/stage/$REV; did \`$0 stage --go\` run?" >&2
    [[ -n "${WANDB_API_KEY:-}" ]] || { echo "WANDB_API_KEY is not set" >&2; exit 1; }
  fi

  # 1. vLLM rollout server: the serve line of the config header, template from the staged copy.
  run "$HF" jobs run "${NS[@]}" --detach --quiet \
    --name "$run_id-vllm" --flavor h200 --timeout "${minutes}m" \
    --network-group "$group" --network-alias vllm \
    "${labels[@]}" --label role=server \
    -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN \
    -v "hf://buckets/$BUCKET:/bucket:ro" \
    "$VLLM_IMAGE" -- \
    vllm serve "$MODEL" --port 8000 --weight-transfer-config '{"backend":"nccl"}' \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
    --chat-template "/bucket/stage/$REV/jinja/qwen3.6-reasoning-effort.jinja" --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs --moe-backend triton --enable-prefix-caching

  if ((go)); then
    local owner=${WF_NAMESPACE:-$("$HF" auth whoami --format json | python3 -c 'import json, sys; print(json.load(sys.stdin)["user"])')}
    server_id=$("$HF" jobs ps "${NS[@]}" --label "run=$run_id" --label role=server --quiet | head -1)
    [[ -n "$server_id" ]] || { echo "server job not found; stop it with: $0 cancel-all --go" >&2; exit 1; }
    server_id=$owner/$server_id
  else
    server_id='<namespace>/<server-job-id>'
  fi

  # 2. Trainer: unpack the staged code over the image's /workspace, then wallfacer/launch/job_train.sh, which builds
  #    the dataset, waits for the server, trains, and cancels the server job on exit.
  local stage_dir=/outputs/stage/$REV
  run "$HF" jobs run "${NS[@]}" --detach \
    --name "$run_id-trainer" --flavor h200 --timeout "${minutes}m" \
    --network-group "$group" \
    "${labels[@]}" --label role=trainer \
    --secrets HF_TOKEN --secrets WANDB_API_KEY \
    -e WANDB_ENTITY=${WANDB_ENTITY} -e WANDB_PROJECT=wallfacer -e "WANDB_NAME=$run_id" \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/root/.cache/huggingface \
    -e "WF_SERVER_JOB=$server_id" \
    -v "hf://buckets/$BUCKET:/outputs" \
    "$TRAIN_IMAGE" -- \
    bash -lc "tar -xf $stage_dir/code.tar -C /workspace && exec bash /workspace/wallfacer/launch/job_train.sh \
wallfacer/configs/$config /outputs/runs/$run_id \"http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000\" $stage_dir/data"

  echo "# follow: $HF jobs ps ${NS[*]} --label run=$run_id; $HF jobs logs -f <id>; stop: $0 cancel-all --go"
}

cancel_all() {
  local ids
  ids=$("$HF" jobs ps "${NS[@]}" --label project=wallfacer --quiet || true)
  echo "+ $HF jobs ps ${NS[*]} --label project=wallfacer --quiet  ->  ${ids:-<none running>}"
  local id
  for id in $ids; do run "$HF" jobs cancel "${NS[@]}" "$id"; done
}

case $cmd in
  stage) stage ;;
  probe) probe ;;
  smoke) launch smoke wallfacer-qwen36-35b-a3b-smoke.yaml 15 ;;
  main) launch main wallfacer-qwen36-35b-a3b.yaml 90 ;;
  cancel-all) cancel_all ;;
  *) usage ;;
esac
