#!/usr/bin/env bash
# Run the Phase 1b smoke or the Phase 4 main run on a Brev VM prepared by setup.sh:
#
#   HF_TOKEN=... WANDB_API_KEY=... bash run.sh {smoke|main} <rev> <scratch_dir> [--dry-run|--go]
#
# Halo's docker-compose.vllm.yml plus wallfacer/launch/brev/compose.yml: vLLM on GPU 1, the trainer on GPU 0, host
# network, the weight sync over 127.0.0.1. Hard limits from the caps at about $10/h for the VM [UNVERIFIED Brev
# price]: smoke 90 min ($15, as on HF), main 480 min ($80, not HF's 540, so smoke + main fit the $100 Brev credit
# with room for setup; WF_MINUTES overrides). The whole compose stack is killed at the limit and
# torn down on any exit; checkpoints land in <scratch_dir>/runs/<run>. WF_SHUTDOWN=1 powers the VM off afterwards.
# --dry-run (the default) prints the command; --go runs it.
set -euo pipefail
[[ $# -ge 3 ]] || { sed -n '2,11p' "$0"; exit 2; }
phase=$1 rev=$2 scratch=$3 go=0
[[ ${4:-} == --go ]] && go=1
case $phase in
  smoke) config=wallfacer-qwen36-35b-a3b-smoke.yaml minutes=90 ;;
  main) config=wallfacer-qwen36-35b-a3b.yaml minutes=480 ;;
  *) echo "phase must be smoke or main" >&2; exit 2 ;;
esac
minutes=${WF_MINUTES:-$minutes}

export WF_CONFIG=$config WF_STAGE=$scratch/stage/$rev HALO_SCRATCH=$scratch HF_HOME=$scratch/hf
export WF_RUN=wallfacer-$phase-brev-$(date -u +%m%d-%H%M)
export TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
export VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
export VLLM_CUDA_DEVICES=1 TRAINER_CUDA_DEVICES=0
# The serve line of the Qwen3.6 config headers, as the base compose file's variables.
export VLLM_MODEL=Qwen/Qwen3.6-35B-A3B VLLM_MOE_BACKEND=triton VLLM_TOOL_PARSER=qwen3_xml VLLM_REASONING_PARSER=qwen3
export VLLM_CHAT_TEMPLATE=/jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja
compose=(docker compose -f docker-compose.vllm.yml -f wallfacer/launch/brev/compose.yml)
up=(timeout --signal=INT --kill-after=2m "${minutes}m" "${compose[@]}" up --abort-on-container-exit
  --exit-code-from training)

echo "# $phase on Brev: $config, hard limit ${minutes}m, run $WF_RUN, stage $WF_STAGE"
echo "+ cd $scratch/repo && ${up[*]}"
echo "+ ${compose[*]} down"
((go)) || exit 0

: "${HF_TOKEN:?export HF_TOKEN}" "${WANDB_API_KEY:?export WANDB_API_KEY}"
cd "$scratch/repo"
mkdir -p "$scratch/wfdata" "$scratch/tmp"
status=0
"${up[@]}" || status=$?
"${compose[@]}" down || true
echo "exit $status; checkpoints in $scratch/runs/$WF_RUN"
if [[ ${WF_SHUTDOWN:-0} == 1 ]]; then sudo shutdown -h now; fi
exit "$status"
