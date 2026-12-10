#!/usr/bin/env bash
# The test chain's reserve panel (PREREGISTRATION 15.12) on ONE Hugging Face Jobs h200, launched by
# wallfacer/launch/hfjobs_reserve.py, which sets the env. Same plumbing as the Brev runner (tc_vm.sh): one vLLM server
# for both models (the base under its own name, WF-1 under its Hub id), eval.py per 50-row chunk, SLOTS chunks at a
# time, then up to 3 retry rounds for rows with no error-free episode (section 8). Prints only job names, exit codes,
# episode and error counts: never a score (section 11).
#
# The job runs Halo's hopper image, the Brev eval client's image. vLLM is not in it, so the engine is built in a venv
# the way Dockerfile.vllm does (hfjobs_async_remote.sh step 2) and serves with tc_vm.sh's flags.
#
# Env: WF_LABEL, WF_BUCKET (hf://buckets/<ns>/<bucket>/runs/<label>), WF_STOP_AT (epoch s: start no job after
# WF_STOP_AT - 25 min, stop everything at WF_STOP_AT), SLOTS (default 4), HF_TOKEN (secret; bucket read/write).
# Inputs under $WF_BUCKET/inputs: code.tar, adapter/, s/{jobs.tsv,tc_retry.py,data/*.jsonl}.
# Outputs under $WF_BUCKET/out: runs/<dir>/<job>.{json,trajectories.jsonl,log,done}, work.log, vllm.log,
# vllm-setup.log, STATUS (running | done | failed <step>). Uploaded after every job.
set -uo pipefail
: "${WF_LABEL:?}" "${WF_BUCKET:?}" "${WF_STOP_AT:?}"
SLOTS=${SLOTS:-4} WORKERS=50
D=/data/wf
[[ -d /data && -w /data ]] || D=/tmp/wf
IN=$D/inputs OUT=$D/out VENV=$D/vllm-venv PATCHES=$D/vllm-patches
S=$OUT  # tc_retry.py layout: $S/data, $S/runs, $S/jobs.tsv
mkdir -p "$OUT/runs" "$IN" "$D/hf" "$D/tmp"
export HF_HOME=$D/hf
python3 -m pip install -q --no-cache-dir --target "$D/uv" uv==0.9.5 || exit 1
uv() { PYTHONPATH="$D/uv" python3 -m uv "$@"; }
uv venv -q --python 3.12 "$D/hfcli" && uv pip install -q --python "$D/hfcli/bin/python" "huggingface_hub==2.5.0" || exit 1
hf() { "$D/hfcli/bin/hf" "$@"; }
MODEL=Qwen/Qwen3.6-35B-A3B
WF1=Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/work.log"; }
status() { echo "$*" > "$OUT/STATUS"; }
upload() { hf buckets sync "$OUT" "$WF_BUCKET/out" --quiet --exclude "data/*" >/dev/null 2>&1 || echo "upload failed $(date -u +%T)" >&2; }
fail() { status "failed $1"; log "FAILED: $1"; upload; exit 1; }
status running

# 1. Inputs and code.
hf buckets sync "$WF_BUCKET/inputs" "$IN" --quiet || fail "inputs"
mkdir -p /workspace && tar -xf "$IN/code.tar" -C /workspace || fail "code"
cp -r "$IN/s/." "$S/"
cd /workspace

# 2. vLLM engine venv and the weights, in parallel.
(
  set -e
  uv venv -q --python 3.12 "$VENV"
  uv pip install -q --python "$VENV/bin/python" "vllm==0.32.0" --torch-backend cu130
  PYTHONPATH=docker "$VENV/bin/python" docker/vllm/patches/patch_vllm_source.py
  nccl=$("$VENV/bin/python" docker/nccl_pin.py uv.lock)
  uv pip install -q --python "$VENV/bin/python" "nvidia-nccl-cu13==$nccl" --no-deps
  "$VENV/bin/python" docker/nccl_pin.py uv.lock --verify
  mkdir -p "$PATCHES/p" "$PATCHES/compat/halo/weight_sync/transport"
  touch "$PATCHES/compat/halo/__init__.py" "$PATCHES/compat/halo/weight_sync/__init__.py" \
    "$PATCHES/compat/halo/weight_sync/transport/__init__.py"
  echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' \
    > "$PATCHES/compat/halo/weight_sync/transport/nccl_library.py"
  cp docker/vllm/patches/{vllm_topp_split_guard_patch,vllm_layerwise_reload_patch,vllm_weight_transfer_reinit_patch,vllm_reasoning_forced_end_patch,vllm_thinking_budget_completion_patch,vllm_image_identity_patch,sitecustomize}.py "$PATCHES/p/"
  "$VENV/bin/python" -c 'import vllm; print("vllm", vllm.__version__)'
) > "$OUT/vllm-setup.log" 2>&1 &
venv_pid=$!
hf download "$MODEL" --quiet > "$OUT/download.log" 2>&1 &
dl_pid=$!
wait $venv_pid || fail "vllm venv (see vllm-setup.log)"
wait $dl_pid || fail "weights download"
log "setup done"

# 3. Server: tc_vm.sh's serve line (competition/SUBMISSION.md's, plus the adapter under its Hub id).
nccl_so=$("$VENV/bin/python" -c 'import nvidia.nccl, os; print(os.path.join(nvidia.nccl.__path__[0], "lib/libnccl.so.2"))')
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PATCHES/p:$PATCHES/compat" VLLM_NCCL_SO_PATH=$nccl_so VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  "$VENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 32768 \
  --gpu-memory-utilization 0.9 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --chat-template jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja --enable-prefix-caching \
  --moe-backend triton --enable-lora --max-lora-rank 64 --lora-modules "$WF1=$IN/adapter" > "$OUT/vllm.log" 2>&1 &
srv=$!
up() { python3 -c 'import urllib.request, sys; sys.exit(sys.argv[1] not in urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5).read().decode())' "$WF1" 2>/dev/null; }
until up; do
  kill -0 $srv 2>/dev/null || fail "vllm exited (see vllm.log)"
  (( $(date +%s) < WF_STOP_AT )) || fail "deadline before the server was up"
  sleep 15
done
log "serving: $MODEL, $WF1"

# 4. Jobs (jobs.tsv lines: name model split file rows seed dir), SLOTS at a time, each uploaded when it ends.
run_job() {
  IFS=$'\t' read -r name model split file rows seed dir <<< "$1"
  out=$S/runs/$dir
  mkdir -p "$out"
  [[ -f $out/$name.done && $(cat "$out/$name.done") == 0 ]] && return 0
  if (( $(date +%s) > WF_STOP_AT - 1500 )); then log "SKIPPED $dir/$name (deadline)"; return 0; fi
  status=0
  PYTHONPATH=/workspace HALO_IN_CONTAINER=1 OMP_NUM_THREADS=4 TMPDIR=$D/tmp \
    timeout --kill-after=1m $(( WF_STOP_AT - $(date +%s) )) python3 wallfacer/eval.py --model "$model" --seed "$seed" \
    --base_url http://127.0.0.1:8000/v1 --split "$split" --dataset "$S/data/$file" --num_rows "$rows" \
    --api_key none --training_config wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml \
    --output_path "$out/$name.json" --save_trajectories "$out/$name.trajectories.jsonl" \
    --max_workers "$WORKERS" --allow_unfrozen > "$out/$name.log" 2>&1 || status=$?
  echo "$status" > "$out/$name.done"
  log "JOB_DONE $dir/$name exit $status $(python3 "$S/tc_retry.py" count "$out/$name.trajectories.jsonl" 2>/dev/null)"
  upload
}
run_list() {
  [[ -s $1 ]] || return 0
  export -f run_job log upload hf status; export S D OUT WORKERS WF_STOP_AT WF_BUCKET
  tr '\n' '\0' < "$1" | xargs -0 -P "$SLOTS" -I{} bash -c 'run_job "$1"' _ {}
}
run_list "$S/jobs.tsv"
for k in 1 2 3; do
  python3 "$S/tc_retry.py" retry "$S" "$S/jobs.tsv" "$k" > "$S/retry$k.tsv"
  [[ -s $S/retry$k.tsv ]] || break
  log "RETRY_ROUND $k: $(wc -l < "$S/retry$k.tsv") jobs"
  run_list "$S/retry$k.tsv"
  cat "$S/retry$k.tsv" >> "$S/jobs.tsv"
done
kill $srv 2>/dev/null
log "ALL_DONE"
status done
upload
exit 0
