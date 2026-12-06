#!/usr/bin/env bash
# WF-Async (WINPLAN section 4) on two Brev 1x H200 VMs: Brev offers no 2x H200 VM, so the vLLM rollout server and the
# trainer run on one VM each and Halo's NCCL weight sync crosses the VMs' private network (VLLM_GROUP_HOST = the
# trainer's private IPv4). Run on each VM, from the repo extracted under <scratch>/repo (the local driver copies the
# repo, dev.jsonl, the fresh train rows and the WF-1 adapter there; no token reaches the VMs: the base model is public):
#
#   bash async_grpo.sh setup <scratch> {serve|train|rollout} # port reservation, image pull(s), weights
#   bash async_grpo.sh serve <scratch>                      # vLLM rollout server on :8000, detached (container wf-vllm)
#   bash async_grpo.sh train <scratch> <run> <server_ip> <own_ip> <train_sha256> [--go]
#   bash async_grpo.sh rollout <scratch> <run> <rows.jsonl> <K> [--go]   # WF-1R: K WF-1 episodes per row, one VM
#
# train runs wallfacer/launch/job_train.sh with wallfacer-qwen36-35b-a3b-async.yaml (override with WF_CONFIG), the
# WF-1 warm start (<scratch>/adapter), metrics to <scratch>/runs/<run>/metrics.jsonl and checkpoints under
# <scratch>/runs/<run>. WF_MINUTES (default 400) is a backstop only: the driver deletes both VMs at the cost cap.
# rollout serves base + the WF-1 LoRA (<scratch>/stage/adapter) on this VM and runs wallfacer/eval.py (train split,
# unseeded, reasoning saved, as modal_eval.py --stage-a) into <scratch>/runs/<run>/rollouts.{json,trajectories.jsonl}.
set -euo pipefail
[[ $# -ge 2 ]] || { sed -n '2,16p' "$0"; exit 2; }
role=$1 scratch=$2
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
MODEL=Qwen/Qwen3.6-35B-A3B
TEMPLATE=jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja
# The no-fabric NCCL recipe of docker-compose.vllm.yml, IPv4 sockets on the VM's NIC (not docker or loopback).
NCCL=(-e NCCL_DEBUG=WARN -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_SOCKET_FAMILY=AF_INET
  -e "NCCL_SOCKET_IFNAME=^docker,veth,lo")

case $role in
  setup)
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    docker version --format '{{.Server.Version}}'
    # The trainer binds the weight-sync port 51216 (rollout_group_port) inside Linux's ephemeral range.
    sudo sysctl -w net.ipv4.ip_local_reserved_ports=51216
    mkdir -p "$scratch/hf" "$scratch/runs" "$scratch/wfdata" "$scratch/tmp"
    case ${3:?serve, train or rollout} in
      serve) docker pull -q "$VLLM_IMAGE" ;;
      train) docker pull -q "$TRAIN_IMAGE" ;;
      rollout) docker pull -q "$VLLM_IMAGE" && docker pull -q "$TRAIN_IMAGE" ;;
      *) echo "setup takes serve, train or rollout" >&2; exit 2 ;;
    esac
    # Each VM loads the weights from its own cache; the VM has no pip, the vLLM image carries the hf CLI.
    [[ $3 == train ]] && docker pull -q "$VLLM_IMAGE"
    docker run --rm -v "$scratch/hf:/root/.cache/huggingface" --entrypoint hf "$VLLM_IMAGE" download "$MODEL" --quiet
    echo "setup done"
    ;;
  serve)
    docker rm -f wf-vllm >/dev/null 2>&1 || true
    # hfjobs_remote.rollout_command's line: the eval server's flags plus the NCCL weight-transfer receiver, token ids
    # and processed logprobs; no --enable-lora (Halo syncs the LoRA merged into the weights).
    docker run -d --name wf-vllm --gpus all -e CUDA_VISIBLE_DEVICES=0 --ipc host --network host \
      -e VLLM_SERVER_DEV_MODE=1 -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 "${NCCL[@]}" \
      -v "$scratch/hf:/root/.cache/huggingface" -v "$scratch/repo/jinja-templates:/jinja-templates:ro" \
      --entrypoint vllm "$VLLM_IMAGE" serve "$MODEL" --port 8000 --max-model-len 32768 \
      --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
      --chat-template "/$TEMPLATE" --enable-prefix-caching --moe-backend triton \
      --weight-transfer-config '{"backend": "nccl"}' --return-tokens-as-token-ids \
      --logprobs-mode processed_logprobs --gpu-memory-utilization 0.85 --dtype auto
    echo "started wf-vllm; docker logs -f wf-vllm"
    ;;
  train)
    [[ $# -ge 6 ]] || { sed -n '2,16p' "$0"; exit 2; }
    run=$3 server_ip=$4 own_ip=$5 train_sha=$6 go=0
    [[ ${7:-} == --go ]] && go=1
    config=${WF_CONFIG:-wallfacer/configs/wallfacer-qwen36-35b-a3b-async.yaml}
    minutes=${WF_MINUTES:-400}
    out=$scratch/runs/$run
    cmd=(timeout --signal=INT --kill-after=2m "${minutes}m" docker run --rm --name wf-train --gpus all
      -e CUDA_VISIBLE_DEVICES=0 --ipc host --network host --shm-size=32g "${NCCL[@]}"
      -e "VLLM_GROUP_HOST=$own_ip" -e HF_HOME=/root/.cache/huggingface -e PYTHONPATH=/workspace
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_DEVICE_MAX_CONNECTIONS=1
      -e HALO_WEIGHT_SYNC_CHUNK_MB=256 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1
      -e NUMEXPR_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -e RAY_num_server_call_thread=1
      -e HALO_IN_CONTAINER=1 -e HALO_DATA_ROOT="$scratch" -e TMPDIR="$scratch/tmp"
      -e WF_INIT_ADAPTER=/wfstage/adapter -e "WF_METRICS_JSONL=$out/metrics.jsonl"
      -e WF_TRAIN_FILE=/wfstage/data/rows.jsonl -e "WF_TRAIN_SHA256=$train_sha"
      -v "$scratch/repo:/workspace" -v "$scratch/hf:/root/.cache/huggingface" -v "$scratch:$scratch"
      -v "$scratch/stage:/wfstage:ro" -v "$scratch/wfdata:/wfdata" -w /workspace --entrypoint bash
      "$TRAIN_IMAGE" wallfacer/launch/job_train.sh "$config" "$out" "http://$server_ip:8000" /wfstage/data)
    echo "# WF-Async train: $config, run $run, server $server_ip, sync host $own_ip, limit ${minutes}m"
    echo "+ ${cmd[*]}"
    ((go)) || exit 0
    mkdir -p "$out"
    status=0
    "${cmd[@]}" > "$out/train.log" 2>&1 || status=$?
    echo "exit $status" | tee -a "$out/train.log"
    exit "$status"
    ;;
  rollout)
    [[ $# -ge 5 ]] || { sed -n '2,16p' "$0"; exit 2; }
    run=$3 rows=$4 k=$5 go=0
    [[ ${6:-} == --go ]] && go=1
    out=$scratch/runs/$run
    serve=(docker run -d --name wf-vllm-lora --gpus all -e CUDA_VISIBLE_DEVICES=0 --ipc host --network host
      -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 -v "$scratch/hf:/root/.cache/huggingface"
      -v "$scratch/repo/jinja-templates:/jinja-templates:ro" -v "$scratch/stage/adapter:/adapter:ro"
      --entrypoint vllm "$VLLM_IMAGE" serve "$MODEL" --port 8000 --max-model-len 32768
      --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
      --chat-template "/$TEMPLATE" --enable-prefix-caching --moe-backend triton
      --enable-lora --max-lora-rank 64 --lora-modules wallfacer=/adapter --gpu-memory-utilization 0.90)
    # modal_eval.py's Stage A pass: a rows file other than train.jsonl runs --allow_unfrozen --unseeded.
    client=(docker run --rm --name wf-rollout --network host -e PYTHONPATH=/workspace -e HALO_IN_CONTAINER=1
      -v "$scratch/repo:/workspace" -v "$(realpath "$rows"):/rows.jsonl:ro" -v "$out:/out" -w /workspace
      --entrypoint python "$TRAIN_IMAGE" wallfacer/eval.py --model wallfacer --seed 0
      --base_url http://127.0.0.1:8000/v1 --split train --dataset /rows.jsonl --num_rows "$(wc -l < "$rows")"
      --api_key none --training_config wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml
      --output_path /out/rollouts.json --save_trajectories /out/rollouts.trajectories.jsonl
      --max_workers "${WF_WORKERS:-96}" --num_samples "$k" --allow_unfrozen --unseeded --save_reasoning)
    echo "+ ${serve[*]}"
    echo "+ ${client[*]}"
    ((go)) || exit 0
    mkdir -p "$out"
    # Chunks reuse a healthy server from the previous chunk.
    if ! curl -sf http://127.0.0.1:8000/health >/dev/null; then
      docker rm -f wf-vllm-lora >/dev/null 2>&1 || true
      "${serve[@]}"
    fi
    until curl -sf http://127.0.0.1:8000/health >/dev/null; do
      docker ps -q -f name=wf-vllm-lora | grep -q . || { docker logs --tail 50 wf-vllm-lora; exit 1; }
      sleep 15
    done
    status=0
    "${client[@]}" > "$out/rollout.log" 2>&1 || status=$?
    docker logs --tail 300 wf-vllm-lora > "$out/vllm.log" 2>&1 || true
    echo "exit $status" | tee -a "$out/rollout.log"
    exit "$status"
    ;;
  *) echo "role must be setup, serve, train or rollout" >&2; exit 2 ;;
esac
