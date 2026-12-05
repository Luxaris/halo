#!/usr/bin/env bash
# WF-HM SFT warm start on a 1x H200 Brev VM prepared by setup.sh (the repo extracted under <scratch>/repo):
#
#   HF_TOKEN=... bash hm_sft.sh {smoke|main} <scratch_dir> <rows.jsonl> [--go]
#
# Runs Halo's hopper image (plus tilelang 0.1.16 and the Qwen3.6 template, as modal_sft.py) with `python scripts/training/sft.py wallfacer/configs/wallfacer-qwen36-hm-sft.yaml`.
# smoke: one optimizer step (--max_steps=1), hard limit 25 min (about $3 at roughly $7/h for one H200
# [UNVERIFIED Brev price]). main: the config's 2 epochs, hard limit 200 min. The adapter lands in
# <scratch>/runs/<run>/checkpoints; copy it off with `hf upload` (private repo) before deleting the VM.
# WF_SHUTDOWN=1 powers the VM off afterwards. Without --go it prints the command only.
set -euo pipefail
[[ $# -ge 3 ]] || { sed -n '2,10p' "$0"; exit 2; }
phase=$1 scratch=$2 rows=$3 go=0
[[ ${4:-} == --go ]] && go=1
case $phase in
  smoke) minutes=25 extra=(--max_steps=1 --save_strategy=no) ;;
  main) minutes=200 extra=() ;;
  *) echo "phase must be smoke or main" >&2; exit 2 ;;
esac
minutes=${WF_MINUTES:-$minutes}
read -ra more <<< "${WF_EXTRA:-}"  # extra trainer flags, e.g. WF_EXTRA="--num_train_epochs=1"
extra+=("${more[@]}")
run=wallfacer-hm-$phase-$(date -u +%m%d-%H%M)
image=public.ecr.aws/whitecircle/halo:hopper-1.3.0
template=jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja
out=$scratch/runs/$run
cmd=(timeout --signal=INT --kill-after=2m "${minutes}m" docker run --rm --gpus device=0 --ipc=host --shm-size=32g
  -e HF_TOKEN -e HF_HOME=/hf -e PYTHONPATH=/workspace -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e HALO_IN_CONTAINER=1 -e OMP_NUM_THREADS=8
  -v "$scratch/repo/wallfacer:/workspace/wallfacer:ro" -v "$scratch/hf:/hf" -v "$(realpath "$rows"):/workspace/hm/rows.jsonl:ro"
  -v "$scratch/repo/$template:/workspace/$template:ro" -v "$out:/workspace/checkpoints" -w /workspace --entrypoint bash
  "$image" -c "pip install -q tilelang==0.1.16 && python scripts/training/sft.py \
  wallfacer/configs/wallfacer-qwen36-hm-sft.yaml --output_dir=/workspace/checkpoints/adapter ${extra[*]}")
echo "# WF-HM $phase on Brev: hard limit ${minutes}m, run $run, rows $rows ($(wc -l < "$rows") rows)"
echo "+ ${cmd[*]}"
((go)) || exit 0

: "${HF_TOKEN:?export HF_TOKEN}"
mkdir -p "$out" "$scratch/hf"
status=0
"${cmd[@]}" 2>&1 | tee "$out/sft.log" || status=$?
echo "exit $status; adapter in $out/adapter"
if [[ ${WF_SHUTDOWN:-0} == 1 ]]; then sudo shutdown -h now; fi
exit "$status"
