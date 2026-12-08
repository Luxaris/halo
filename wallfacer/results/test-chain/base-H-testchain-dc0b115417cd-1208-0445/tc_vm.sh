#!/usr/bin/env bash
# Test chain runner on the Brev H200 VM (PREREGISTRATION 15.9). Layout under S (default /home/ubuntu/wf):
# repo/ (git archive of HEAD), stage/adapter/ (WF-1), data/ (chunk files), jobs.tsv, smoke.tsv, runs/<dir>/.
#   tc_vm.sh all [S]       setup, serve, 2-row dev smoke per model, every job, then up to 3 retry rounds
#   tc_vm.sh job LINE [S]  one job (a jobs.tsv line), used by `all` through xargs
# Prints only job names, exit codes, episode and error counts: never a score (section 11).
set -uo pipefail
cmd=$1
S=${3:-${S:-/home/ubuntu/wf}}
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
MODEL=Qwen/Qwen3.6-35B-A3B
WF1=Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi
SLOTS=${SLOTS:-3} WORKERS=${WORKERS:-50}
log() { echo "$(date -u +%FT%TZ) $*"; }

run_job() {  # name model split file rows seed dir
  IFS=$'\t' read -r name model split file rows seed dir <<< "$1"
  out=$S/runs/$dir
  mkdir -p "$out"
  [[ -f $out/$name.done && $(cat "$out/$name.done") == 0 ]] && return 0
  # DRAIN (touched by the driver near the cap): start no new job, so a stop loses no running episode.
  [[ -f $S/DRAIN ]] && { log "SKIPPED $dir/$name (drain)"; return 0; }
  cname=tc-$(echo "$dir-$name" | tr -c 'a-zA-Z0-9_.-' '_' | tail -c 60)
  docker rm -f "$cname" >/dev/null 2>&1 || true
  status=0
  docker run --rm --name "$cname" --network host -e PYTHONPATH=/workspace -e HALO_IN_CONTAINER=1 \
    -e OMP_NUM_THREADS=4 -v "$S/repo:/workspace" -v "$S/data:/data:ro" -v "$out:/out" -w /workspace \
    --entrypoint python "$TRAIN_IMAGE" wallfacer/eval.py --model "$model" --seed "$seed" \
    --base_url http://127.0.0.1:8000/v1 --split "$split" --dataset "/data/$file" --num_rows "$rows" \
    --api_key none --training_config wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml \
    --output_path "/out/$name.json" --save_trajectories "/out/$name.trajectories.jsonl" \
    --max_workers "$WORKERS" --allow_unfrozen > "$out/$name.log" 2>&1 || status=$?
  echo "$status" > "$out/$name.done"
  log "JOB_DONE $dir/$name exit $status $(python3 "$S/tc_retry.py" count "$out/$name.trajectories.jsonl" 2>/dev/null)"
}

serve() {
  docker rm -f tc-vllm >/dev/null 2>&1 || true
  # competition/SUBMISSION.md's serve line, plus the adapter under its Hub id; the base keeps its own name.
  docker run -d --name tc-vllm --gpus all -e CUDA_VISIBLE_DEVICES=0 --ipc host --network host \
    -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 -v "$S/hf:/root/.cache/huggingface" \
    -v "$S/repo/jinja-templates:/jinja-templates:ro" -v "$S/stage/adapter:/adapter:ro" \
    --entrypoint vllm "$VLLM_IMAGE" serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 32768 \
    --gpu-memory-utilization 0.9 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
    --chat-template /jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja --enable-prefix-caching \
    --moe-backend triton --enable-lora --max-lora-rank 64 --lora-modules "$WF1=/adapter"
  until curl -sf http://127.0.0.1:8000/v1/models | grep -q "$WF1"; do
    docker ps -q -f name=tc-vllm | grep -q . || { docker logs --tail 80 tc-vllm; return 1; }
    sleep 15
  done
  log "serving: $(curl -sf http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys;print([m["id"] for m in json.load(sys.stdin)["data"]])')"
}

run_list() {  # tsv file
  [[ -s $1 ]] || return 0
  export -f run_job log; export S TRAIN_IMAGE WORKERS
  tr '\n' '\0' < "$1" | xargs -0 -P "$SLOTS" -I{} bash -c 'run_job "$1"' _ {}
}

case $cmd in
  job) run_job "$2" ;;
  all)
    if ! mountpoint -q "$S/hf"; then
      sudo mkdir -p "$S/hf" && sudo mount -t tmpfs -o size=90G tmpfs "$S/hf" && sudo chown "$(id -u):$(id -g)" "$S/hf"
    fi
    df -h / "$S/hf" | tail -2
    # The train image pull (about 13 min) overlaps the vLLM image pull and the weight download (about 10 min).
    docker pull -q "$TRAIN_IMAGE" > "$S/train-pull.log" 2>&1 &
    pull=$!
    bash "$S/repo/wallfacer/launch/brev/async_grpo.sh" setup "$S" serve || { log "SETUP_FAILED"; exit 1; }
    wait "$pull" || { log "SETUP_FAILED: train image pull"; exit 1; }
    log "setup done"
    serve || { log "SERVE_FAILED"; exit 1; }
    run_list "$S/smoke.tsv"
    python3 "$S/tc_retry.py" smoke "$S" "$S/smoke.tsv" || { log "SMOKE_FAILED"; exit 1; }
    log "SMOKE_OK"
    run_list "$S/jobs.tsv"
    for k in 1 2 3; do
      python3 "$S/tc_retry.py" retry "$S" "$S/jobs.tsv" "$k" > "$S/retry$k.tsv"
      [[ -s $S/retry$k.tsv && ! -f $S/DRAIN ]] || break
      log "RETRY_ROUND $k: $(wc -l < "$S/retry$k.tsv") jobs, $(cut -f5 "$S/retry$k.tsv" | python3 -c "import sys;print(sum(map(int,sys.stdin)))") episodes"
      run_list "$S/retry$k.tsv"
      cat "$S/retry$k.tsv" >> "$S/jobs.tsv"
    done
    log "ALL_DONE"
    ;;
  *) echo "usage: tc_vm.sh all|job ..." >&2; exit 2 ;;
esac
