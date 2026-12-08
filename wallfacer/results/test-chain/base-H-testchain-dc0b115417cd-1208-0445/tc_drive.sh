#!/usr/bin/env bash
# Test chain driver (PREREGISTRATION 15.9) on one Brev 1x H200: tc_prepare.py hash-checks and chunks the panels,
# tc_vm.sh runs setup, one vLLM (base + the WF-1 LoRA), a 2-row dev smoke per model, then every job and up to 3
# retry rounds. This driver copies finished files every 2 minutes, stops at CAP dollars (VM rate $6.48/h from the
# create call), deletes the VM and writes the ledger. wfasync_guard.sh WORKDIR wftc- deletes the VM at WORKDIR/deadline.
#   tc_drive.sh WORKDIR            (DRY=1: prepare and print the plan, no VM; ONLY=<run dir regex>: those jobs only,
#                                   e.g. ONLY='^base-H$' for the non-test end-to-end check)
# The log holds job names, exit codes, episode and error counts only: no score is printed (section 11).
set -uo pipefail
W=$1
B=$HOME/.local/bin/brev
REPO=$HOME/projects/Wallfacer
SC=$HOME/.cache/wallfacer/scripts
CAP=${CAP:-45} RATE=6.48 VM=${VM:-wftc-1} TYPE=gpu-h200-sxm.1gpu-16vcpu-200gb
S=/home/ubuntu/wf
SSH=(ssh -o ConnectTimeout=20 -o BatchMode=yes)
ADAPTER=$HOME/.cache/wallfacer/rft-sft/wgrpo-f678a15eb057-1204-2017/adapter
ADAPTER_SHA=d81aae48c57287e70b3f32eac9fd0335a4c8238f11861a57154ecb0b8659f1f2
mkdir -p "$W/out"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$W/drive.log"; }
cost() { python3 -c "import time;print(round((time.time()-$(cat "$W/t0"))/3600*$RATE,2))"; }
fetch() { rsync -a -e "${SSH[*]}" "$VM:$S/runs/" "$W/out/" >>"$W/rsync.log" 2>&1 || log "fetch failed"; }
stop_all() {
  log "stopping: $1 (cost so far \$$(cost))"
  fetch
  "${SSH[@]}" "$VM" "cat $S/work.log" > "$W/work.log" 2>/dev/null
  $B delete "$VM" >>"$W/drive.log" 2>&1
  usd=$(cost)
  echo "{\"ts\": \"$(date -u +%FT%TZ)\", \"model\": \"test chain 1x h200 (${LABEL:-base + WF-1, PREREGISTRATION 15.9/15.10})\", \"run_id\": \"$RUN\", \"usd\": $usd}" >> "$HOME/.cache/wallfacer/ledger/brev.jsonl"
  log "deleted; Brev \$$usd for $RUN"
  echo "$1" > "$W/STOPPED"
  exit 0
}

if [[ -z ${RESUME:-} ]]; then
  python3 "$SC/tc_prepare.py" "$W" | tee -a "$W/drive.log" || exit 1
  [[ $(sha256sum "$ADAPTER/adapter_model.safetensors" | cut -d' ' -f1) == "$ADAPTER_SHA" ]] || { log "adapter sha mismatch"; exit 1; }
  if [[ -n ${ONLY:-} ]]; then
    awk -F'\t' -v re="$ONLY" '$7 ~ re' "$W/jobs.tsv" > "$W/jobs.only" && mv "$W/jobs.only" "$W/jobs.tsv"
  fi
  # Test panels run only after the training freeze (15.10): TEST_OK=1 must be set on purpose.
  if grep -qP '\t(test|t2|flicker|reserve)\.r' "$W/jobs.tsv" && [[ -z ${TEST_OK:-} ]]; then
    log "jobs include a test panel and TEST_OK is unset: refused"; exit 1
  fi
  cut -f4 "$W/jobs.tsv" "$W/smoke.tsv" | sort -u > "$W/data.list"
  RUN=testchain-$(git -C "$REPO" rev-parse --short=12 HEAD)-$(date -u +%m%d-%H%M)
  echo "$RUN" > "$W/run"
  git -C "$REPO" archive --format=tar -o "$W/repo.tar" HEAD halo scripts jinja-templates wallfacer ':!wallfacer/results'
  log "run $RUN: $(wc -l < "$W/jobs.tsv") jobs, cap \$$CAP"
  if [[ -n ${DRY:-} ]]; then log "DRY: no VM"; exit 0; fi
  echo n | $B ls >/dev/null 2>&1 || { log "brev not logged in"; exit 1; }
  date +%s > "$W/t0"
  python3 -c "print(int($(cat "$W/t0") + $CAP / $RATE * 3600))" > "$W/deadline"
  log "creating $VM"
  $B create "$VM" --type $TYPE --timeout 900 > "$W/create.log" 2>&1
  $B refresh >/dev/null 2>&1 || true
  log "created; cost \$$(cost)"
  until "${SSH[@]}" "$VM" true 2>/dev/null; do sleep 10; done
  "${SSH[@]}" "$VM" "mkdir -p $S/repo $S/stage/adapter $S/data $S/runs"
  scp -q "$W/repo.tar" "$VM:$S/" && "${SSH[@]}" "$VM" "tar -xf $S/repo.tar -C $S/repo"
  scp -q "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" "$VM:$S/stage/adapter/"
  scp -q $(sed "s|^|$W/data/|" "$W/data.list") "$VM:$S/data/"
  scp -q "$W/jobs.tsv" "$W/smoke.tsv" "$SC/tc_vm.sh" "$SC/tc_retry.py" "$VM:$S/"
  "${SSH[@]}" "$VM" "sha256sum $S/stage/adapter/adapter_model.safetensors" | tee -a "$W/drive.log"
  "${SSH[@]}" "$VM" "nohup bash $S/tc_vm.sh all $S > $S/work.log 2>&1 &"
  log "$VM started"
else
  RUN=$(cat "$W/run")
  log "resuming $RUN"
fi

while :; do
  sleep 120
  c=$(cost)
  wl=$("${SSH[@]}" "$VM" "cat $S/work.log" 2>/dev/null)
  fetch
  n=$(grep -c "JOB_DONE" <<< "$wl")
  log "cost \$$c jobs done $n; $(grep -E 'JOB_DONE|SMOKE|RETRY|serving|FAILED|ALL_DONE|smoke ' <<< "$wl" | tail -1)"
  grep -q "SETUP_FAILED\|SERVE_FAILED\|SMOKE_FAILED" <<< "$wl" && stop_all "VM runner failed: $(grep -m1 'FAILED' <<< "$wl")"
  grep -q ALL_DONE <<< "$wl" && stop_all "all jobs done"
  # One wave of 50-row jobs at 150 in flight took 17.5 min ($1.90) on Dec 8; eval.py writes a chunk only at its end,
  # so new jobs stop DRAIN_USD before the hard stop and running ones finish.
  if [[ ! -f $W/DRAIN ]] && python3 -c "import sys;sys.exit(0 if $c >= $CAP - 0.8 - ${DRAIN_USD:-2.3} else 1)"; then
    "${SSH[@]}" "$VM" "touch $S/DRAIN" && touch "$W/DRAIN" && log "drain: no new job starts (cost \$$c)"
  fi
  python3 -c "import sys;sys.exit(0 if $c >= $CAP - 0.8 else 1)" && stop_all "cap \$$CAP"
done
