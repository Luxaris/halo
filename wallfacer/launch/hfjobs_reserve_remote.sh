#!/usr/bin/env bash
# In-job half of wallfacer/launch/hfjobs_reserve.py: the test chain's reserve panel and the Brev run's unretried rows
# on Hugging Face Jobs, as two jobs in one network group. Role `serve` (Halo's vLLM image, the Brev run's digest) runs
# tc_vm.sh's serve line; role `client` (Halo's hopper image, the Brev eval client's digest) runs the jobs the way
# tc_vm.sh does: eval.py per job, SLOTS (3, so 150 episodes) at a time, a hang watchdog (a job older than 45 min, or
# 20 min without a generated token, is killed and restarted, at most 3 attempts), then retry rounds for rows with no
# error-free episode (section 8; 15.13: Brev and HF retries of a row count together, at most 3; s/allow.tsv gives the
# HF tries left for each .hfretry group), uploading every few minutes, then cancels the server.
# Prints only job names, exit codes, episode and error counts: never a score (section 11).
#
# Env (hfjobs_routec._env): WF_REPO, WF_PREFIX, WF_DEADLINE_S, HF_TOKEN (secret); client: WF_SERVER_JOB, SLOTS.
# Inputs (fetched by the bootstrap into $IN): repo.tar (the Brev run's code), adapter/,
# s/{jobs.tsv,allow.tsv,tc_retry.py,data/}.
# Outputs (client) to $WF_REPO $WF_PREFIX/outputs/: runs/<dir>/<job>.{json,trajectories.jsonl,log,done}, work.log,
# client-versions.txt, STATUS; the server uploads serve-versions.txt itself.
set -uo pipefail
role=$1 IN=$2
T0=$(date +%s)
STOP_AT=$(( T0 + WF_DEADLINE_S ))
MODEL=Qwen/Qwen3.6-35B-A3B
WF1=Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi
versions() {
  python3 - "$1" <<'EOF'
import importlib, sys
lines = [f"host role {sys.argv[1]}"]
for m in ("vllm", "torch", "transformers", "openai", "huggingface_hub"):
    try:
        lines.append(f"{m} {importlib.import_module(m).__version__}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"{m} absent ({type(e).__name__})")
print("\n".join(lines))
EOF
}
put() {  # local path, path under outputs/
  python3 -c 'import os, sys; from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj=sys.argv[1], path_in_repo=os.environ["WF_PREFIX"] + "/outputs/" + sys.argv[2], repo_id=os.environ["WF_REPO"], repo_type="dataset")' "$1" "$2"
}
mkdir -p /workspace && tar -xf "$IN/repo.tar" -C /workspace || { echo "code unpack failed"; exit 1; }
cd /workspace

if [[ $role == serve ]]; then
  versions serve > /tmp/serve-versions.txt
  cat /tmp/serve-versions.txt
  put /tmp/serve-versions.txt serve-versions.txt || echo "versions upload failed"
  # tc_vm.sh's serve line; listens on all interfaces (the client is another host in the network group).
  exec env PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
    vllm serve "$MODEL" --port 8000 --max-model-len 32768 \
    --gpu-memory-utilization 0.9 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
    --chat-template jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja --enable-prefix-caching \
    --moe-backend triton --enable-lora --max-lora-rank 64 --lora-modules "$WF1=$IN/adapter"
fi

# --- client ---
S=/tmp/wf/s OUT=/tmp/wf/out SLOTS=${SLOTS:-3} WORKERS=50 HANG_AGE=2700 HANG_STALL=1200
mkdir -p "$S" "$OUT/runs"
cp -r "$IN/s/." "$S/"
ln -s "$OUT/runs" "$S/runs"
URL="http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/work.log"; }
status() { echo "$*" > "$OUT/STATUS"; }
upload() {
  flock /tmp/wf/upload.lock python3 -c 'import os, sys; from huggingface_hub import HfApi; HfApi().upload_folder(folder_path=sys.argv[1], path_in_repo=os.environ["WF_PREFIX"] + "/outputs", repo_id=os.environ["WF_REPO"], repo_type="dataset", commit_message="outputs")' "$OUT" >/dev/null 2>&1 || echo "upload failed $(date -u +%T)" >&2
}
finish() {
  kill "${syncer:-}" 2>/dev/null
  status "$1"
  log "client: $1"
  upload
  python3 -c 'import os; from huggingface_hub import HfApi; ns, j = os.environ["WF_SERVER_JOB"].split("/"); HfApi().cancel_job(job_id=j, namespace=ns)' \
    || echo "server cancel failed"
  exit 0
}
status running
versions client > "$OUT/client-versions.txt"
cat "$OUT/client-versions.txt"
( while sleep 180; do upload; done ) &
syncer=$!
up() { python3 -c 'import urllib.request, sys; sys.exit(sys.argv[2] not in urllib.request.urlopen(sys.argv[1] + "/v1/models", timeout=5).read().decode())' "$URL" "$WF1" 2>/dev/null; }
until up; do
  (( $(date +%s) < STOP_AT - 1500 )) || finish "failed: server not up before the deadline"
  stage=$(python3 -c 'import os; from huggingface_hub import HfApi; ns, j = os.environ["WF_SERVER_JOB"].split("/"); print(HfApi().inspect_job(job_id=j, namespace=ns).status.stage)' 2>/dev/null)
  [[ $stage == ERROR || $stage == COMPLETED || $stage == CANCELED ]] && finish "failed: server job $stage"
  sleep 15
done
log "serving at $URL: $MODEL, $WF1"
python3 -c 'import urllib.request, sys; print("server", urllib.request.urlopen(sys.argv[1] + "/version", timeout=5).read().decode())' "$URL" \
  >> "$OUT/client-versions.txt" 2>&1

run_job() {  # a jobs.tsv line: name model split file rows seed dir
  IFS=$'\t' read -r name model split file rows seed dir <<< "$1"
  out=$S/runs/$dir
  mkdir -p "$out"
  [[ -f $out/$name.done && $(cat "$out/$name.done") == 0 ]] && return 0
  local attempt tag=$dir.$name pid
  for attempt in 1 2 3; do
    if (( $(date +%s) > STOP_AT - 1500 )); then log "SKIPPED $dir/$name (deadline)"; return 0; fi
    status=0
    PYTHONPATH=/workspace HALO_IN_CONTAINER=1 OMP_NUM_THREADS=4 setsid \
      timeout --kill-after=1m $(( STOP_AT - $(date +%s) )) python3 wallfacer/eval.py --model "$model" --seed "$seed" \
      --base_url "$URL/v1" --split "$split" --dataset "$S/data/$file" --num_rows "$rows" \
      --api_key none --training_config wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml \
      --output_path "$out/$name.json" --save_trajectories "$out/$name.trajectories.jsonl" \
      --max_workers "$WORKERS" --allow_unfrozen > "$out/$name.log" 2>&1 &
    pid=$!
    echo "$pid $(date +%s)" > "$S/pids/$tag"
    wait "$pid" || status=$?
    rm -f "$S/pids/$tag"
    [[ -f $S/hang/$tag ]] || break
    rm -f "$S/hang/$tag"
    log "RESTART $dir/$name after a hang (attempt $attempt)"
  done
  echo "$status" > "$out/$name.done"
  log "JOB_DONE $dir/$name exit $status $(python3 "$S/tc_retry.py" count "$out/$name.trajectories.jsonl" 2>/dev/null)"
}
gen_tokens() {
  python3 -c 'import sys, urllib.request
t = urllib.request.urlopen(sys.argv[1] + "/metrics", timeout=10).read().decode()
v = [float(l.split()[-1]) for l in t.splitlines() if l.startswith("vllm:generation_tokens_total")]
print(int(sum(v)) if v else "")' "$URL" 2>/dev/null
}
watchdog() {  # kills hung jobs (their whole process group); run_job finds $S/hang/<tag> and restarts the job
  local last="" since now tok f pid t0
  since=$(date +%s)
  while sleep 60; do
    now=$(date +%s) tok=$(gen_tokens)
    if [[ -n $tok && $tok != "$last" ]]; then last=$tok since=$now; fi
    for f in "$S"/pids/*; do
      [[ -f $f ]] || continue
      read -r pid t0 < "$f"
      if (( now - t0 > HANG_AGE )) || { [[ -n $tok ]] && (( now - since > HANG_STALL && now - t0 > HANG_STALL )); }; then
        touch "$S/hang/$(basename "$f")"
        log "HANG $(basename "$f"): age $(( now - t0 )) s, no new token for $(( now - since )) s; killed"
        kill -- "-$pid" 2>/dev/null
      fi
    done
  done
}
run_list() {
  [[ -s $1 ]] || return 0
  export -f run_job log; export S OUT URL WORKERS STOP_AT
  tr '\n' '\0' < "$1" | xargs -0 -P "$SLOTS" -I{} bash -c 'run_job "$1"' _ {}
}
mkdir -p "$S/pids" "$S/hang"
watchdog &
wd=$!
log "JOBS: $(wc -l < "$S/jobs.tsv") jobs, $(awk -F'\t' '{s += $5} END {print s}' "$S/jobs.tsv") episodes"
run_list "$S/jobs.tsv"
for k in 1 2 3; do
  python3 "$S/tc_retry.py" retry "$S" "$S/jobs.tsv" "$k" > "$S/retry$k.tsv"
  # A .hfretry group may run round k only while its HF tries left (allow.tsv: dir, group, tries) exceed k.
  awk -F'\t' 'NR == FNR {left[$1 "\t" $2] = $3; next}
    {g = $1; sub(/\.retry[0-9]+$/, "", g); if (!((($7 "\t" g) in left)) || left[$7 "\t" g] > k) print}' \
    k="$k" "$S/allow.tsv" "$S/retry$k.tsv" > "$S/r.tsv" && mv "$S/r.tsv" "$S/retry$k.tsv"
  [[ -s $S/retry$k.tsv ]] || break
  log "RETRY_ROUND $k: $(wc -l < "$S/retry$k.tsv") jobs"
  run_list "$S/retry$k.tsv"
  cat "$S/retry$k.tsv" >> "$S/jobs.tsv"
done
kill "$wd" 2>/dev/null
cp "$S/jobs.tsv" "$OUT/jobs.tsv"
log "ALL_DONE"
finish done
