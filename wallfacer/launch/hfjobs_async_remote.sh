#!/usr/bin/env bash
# WF-Async on ONE Hugging Face Jobs h200x2 node (launched by wallfacer/launch/hfjobs_async.py, which sets the env):
# vLLM rollout server on GPU 1, Halo trainer on GPU 0, NCCL weight sync over localhost.
#
# The job runs Halo's hopper (trainer) image. vLLM is not in it (Halo ships it as a separate image), so step 2 builds
# the vLLM image's engine in a venv on the job's disk the way Dockerfile.vllm does: vllm==0.32.0, Halo's source patch
# (docker/vllm/patches/patch_vllm_source.py), the uv.lock NCCL pin (docker/nccl_pin.py), the nccl_compat shim and the
# runtime patches on PYTHONPATH (sitecustomize.py, which also names the build on /server_info for the trainer's image
# check). WF_SETUP_ONLY=1 stops after the server is healthy (the setup check).
#
# Env: WF_LABEL, WF_BUCKET (hf://buckets/<ns>/<bucket>/runs/<label>), WF_TRAIN_SHA256, WF_STOP_AT (epoch s: stop the
# trainer, upload, exit), WF_SYNC_S (upload period, default 300), HF_TOKEN (secret; bucket read/write),
# WF_TRAIN_ARGS (extra train.py overrides, e.g. --max_steps=48), WF_RESUME (optional: a previous slice's
# hf://buckets/.../out/ckpt; its checkpoint-N goes into the output dir and the trainer runs --resume_from_checkpoint=true).
# Inputs under $WF_BUCKET/inputs: code.tar, data/{dev.jsonl,rows.jsonl}, adapter/{adapter_config.json,
# adapter_model.safetensors}. Outputs under $WF_BUCKET/out: metrics.jsonl, train.log, vllm.log, setup.log, the newest
# full checkpoint-N (resumable) under ckpt/, STATUS (running | exit <code> | setup-ok | setup-failed <step>).
set -uo pipefail
: "${WF_LABEL:?}" "${WF_BUCKET:?}" "${WF_TRAIN_SHA256:?}" "${WF_STOP_AT:?}"
D=/data/wf
[[ -d /data && -w /data ]] || D=/tmp/wf  # the flavor's 3 TB ephemeral disk is the container's root otherwise
OUT=$D/out IN=$D/inputs CK=$D/ckpt VENV=$D/vllm-venv PATCHES=$D/vllm-patches
mkdir -p "$OUT" "$IN" "$CK" "$D/hf" "$D/tmp" /wfdata
export HF_HOME=$D/hf
# Side venvs via uv (no ensurepip needed; the image's Python stays untouched). The bucket commands need
# huggingface_hub >= 2.5, the image's may be older.
python3 -m pip install -q --no-cache-dir --target "$D/uv" uv==0.9.5 || exit 1
uv() { PYTHONPATH="$D/uv" python3 -m uv "$@"; }
uv venv -q --python 3.12 "$D/hfcli" && uv pip install -q --python "$D/hfcli/bin/python" "huggingface_hub==2.5.0" || exit 1
hf() { "$D/hfcli/bin/hf" "$@"; }
healthy() { python3 -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)' 2>/dev/null; }
MODEL=Qwen/Qwen3.6-35B-A3B
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/setup.log"; }
status() { echo "$*" > "$OUT/STATUS"; }
upload() {  # outputs + the newest full checkpoint (LoRA + optimizer state, resumable), to the bucket
  local ck
  ck=$(ls -d "$CK"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
  if [[ -n $ck && ! -d $OUT/ckpt/$(basename "$ck") ]]; then
    rm -rf "$OUT/ckpt" && mkdir -p "$OUT/ckpt" && cp -r "$ck" "$OUT/ckpt/"
  fi
  hf buckets sync "$OUT" "$WF_BUCKET/out" --quiet >/dev/null 2>&1 || echo "upload failed $(date -u +%T)" >&2
}
fail() { status "setup-failed $1"; log "FAILED: $1"; upload; exit 1; }
status running

# 1. Inputs and code.
hf buckets sync "$WF_BUCKET/inputs" "$IN" --quiet || fail "inputs"
mkdir -p /workspace && tar -xf "$IN/code.tar" -C /workspace || fail "code"
cd /workspace
[[ $(sha256sum "$IN/data/rows.jsonl" | cut -d' ' -f1) == "$WF_TRAIN_SHA256" ]] || fail "rows sha256"
log "disk $(df -h "$D" | tail -1)"

# 2. vLLM engine venv (Dockerfile.vllm's release steps) and the weights, in parallel with the trainer's setup.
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
# Trainer side: tilelang + the dataset (job_train.sh's steps 1-2; it is run below with the server already up).
export WF_TRAIN_FILE=$IN/data/rows.jsonl WF_TRAIN_SHA256
wait $venv_pid || fail "vllm venv (see vllm-setup.log)"
wait $dl_pid || fail "weights download"
log "vllm venv and weights ready"

# 3. Server on GPU 1 (hfjobs_remote.rollout_command's flags).
nccl_so=$("$VENV/bin/python" -c 'import nvidia.nccl, os; print(os.path.join(nvidia.nccl.__path__[0], "lib/libnccl.so.2"))')
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PATCHES/p:$PATCHES/compat" VLLM_NCCL_SO_PATH=$nccl_so \
  VLLM_USE_V2_MODEL_RUNNER=1 VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  "$VENV/bin/vllm" serve "$MODEL" --port 8000 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --chat-template jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja --enable-prefix-caching --moe-backend triton \
  --weight-transfer-config '{"backend": "nccl"}' --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs --gpu-memory-utilization 0.85 --dtype auto > "$OUT/vllm.log" 2>&1 &
srv=$!
until healthy; do
  kill -0 $srv 2>/dev/null || fail "vllm exited (see vllm.log)"
  (( $(date +%s) < WF_STOP_AT )) || fail "deadline before the server was healthy"
  sleep 15
done
log "server healthy: $(python3 -c 'import urllib.request; print(urllib.request.urlopen("http://127.0.0.1:8000/server_info").read()[:300])')"
if [[ -n ${WF_SETUP_ONLY:-} ]]; then status setup-ok; kill $srv; upload; exit 0; fi

# 4. Trainer on GPU 0 against localhost, uploads every WF_SYNC_S, stop at WF_STOP_AT.
args=${WF_TRAIN_ARGS:-}
if [[ -n ${WF_RESUME:-} ]]; then
  hf buckets sync "$WF_RESUME" "$CK" --quiet || fail "resume download"
  log "resuming from $(ls "$CK")"
  args+=" --resume_from_checkpoint=true"
fi
(
  while sleep "${WF_SYNC_S:-300}"; do upload; done
) &
syncer=$!
CUDA_VISIBLE_DEVICES=0 VLLM_GROUP_HOST=127.0.0.1 WF_INIT_ADAPTER=$IN/adapter WF_METRICS_JSONL=$OUT/metrics.jsonl \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_MAX_CONNECTIONS=1 HALO_WEIGHT_SYNC_CHUNK_MB=256 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAY_num_server_call_thread=1 HALO_IN_CONTAINER=1 \
  TMPDIR=$D/tmp WF_TRAIN_ARGS=$args timeout --signal=INT --kill-after=3m $(( WF_STOP_AT - $(date +%s) )) \
  bash wallfacer/launch/job_train.sh wallfacer/configs/wallfacer-qwen36-35b-a3b-async.yaml "$CK" \
  http://127.0.0.1:8000 "$IN/data" > "$OUT/train.log" 2>&1
code=$?
kill $syncer $srv 2>/dev/null
status "exit $code"
log "trainer exit $code"
upload
exit 0
