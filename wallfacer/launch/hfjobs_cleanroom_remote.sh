#!/usr/bin/env bash
# In-job half of wallfacer/launch/hfjobs_cleanroom.py: the judges' commands, as written in the public checkout, on
# two HF Jobs in one network group, with no token in either container. Role `serve` (Halo's vLLM image) runs the
# serve line of competition/SUBMISSION.md with the adapter flags; role `client` (Halo's training image) runs
# finetune.eval_command of competition/submission.yaml once for the adapter and once as written (base), each timed,
# then a few optimizer steps of run.command. Everything goes to stdout (the job log); nothing is uploaded.
# Env: WF_REPO_URL, WF_REF, WF_DEADLINE_S (seconds after start at which work stops), HF_NETWORK_GROUP_PREFIX.
set -uo pipefail
role=$1
T0=$(date +%s) STOP_AT=$(( $(date +%s) + WF_DEADLINE_S ))
P=${HF_NETWORK_GROUP_PREFIX:-}
say() { echo "CLEANROOM $(date -u +%FT%TZ) $*"; }
left() { echo $(( STOP_AT - $(date +%s) )); }
PY=$(command -v python || command -v python3)

say "role $role; image python $($PY -V 2>&1); token variables set: $(env | grep -ciE '^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HF_API_TOKEN)=' || true)"
[[ -f ~/.cache/huggingface/token || -f ${HF_HOME:-/nonexistent}/token ]] && say "WARNING: a cached HF token file exists"

fetch() {  # a fresh clone of the public repo at WF_REF; the GitHub tarball only if the image has no git
  rm -rf /tmp/repo
  if command -v git > /dev/null; then
    git clone -q --depth 1 --branch "$WF_REF" "$WF_REPO_URL" /tmp/repo || return 1
    say "cloned $WF_REPO_URL $WF_REF at $(git -C /tmp/repo rev-parse HEAD)"
  else
    $PY - "$WF_REPO_URL" "$WF_REF" <<'EOF' || return 1
import io, sys, tarfile, urllib.request
url = sys.argv[1].removesuffix(".git") + f"/archive/refs/heads/{sys.argv[2]}.tar.gz"
tar = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url, timeout=120).read()))
root = tar.getnames()[0].split("/")[0]
tar.extractall("/tmp/x")
import shutil; shutil.move(f"/tmp/x/{root}", "/tmp/repo")
print("CLEANROOM no git in this image: fetched", url)
EOF
  fi
}
fetch || { say "FAILED: could not fetch $WF_REPO_URL $WF_REF"; exit 1; }
cd /tmp/repo

if [[ $role == serve ]]; then
  # The serve line: SUBMISSION.md's first bash block under "Evaluation", plus its second (the adapter flags).
  line=$($PY - <<'EOF'
import re
md = open("competition/SUBMISSION.md").read()
sec = md[md.index("### Evaluation"):]
blocks = re.findall(r"```bash\n(.*?)```", sec, re.S)
print(" ".join(" ".join(x.replace("\\\n", " ").split()) for x in blocks[:2]))
EOF
)
  say "SERVE_LINE $line"
  [[ $line == "vllm serve "* ]] || { say "FAILED: no serve line found"; exit 1; }
  eval "$line" &
  vpid=$!
  while kill -0 "$vpid" 2> /dev/null; do
    if $PY -c "import urllib.request, sys; urllib.request.urlopen(sys.argv[1], timeout=5)" "http://${P}client:9000/STOP" 2> /dev/null \
      || (( $(left) < 0 )); then
      say "stopping the server (client done or deadline)"; kill "$vpid"; sleep 20; kill -9 "$vpid" 2> /dev/null; exit 0
    fi
    sleep 30
  done
  wait "$vpid"; say "FAILED: vllm serve exited with $?"; exit 1
fi

# --- client ---
mkdir -p /tmp/sig && (cd /tmp/sig && exec $PY -m http.server 9000 > /dev/null 2>&1) &
stop_server() { touch /tmp/sig/STOP; }
trap stop_server EXIT
export VLLM_SERVER_URL=http://${P}vllm:8000
$PY - <<'EOF' || { say "FAILED: could not read competition/submission.yaml"; exit 1; }
import yaml
s = yaml.safe_load(open("competition/submission.yaml"))
ev = s["finetune"]["eval_command"]
out = {"eval": ev, "run": s["run"]["command"], "base": ev.split("--model ")[1].split()[0],
       "adapter": s["finetune"]["checkpoint"].removeprefix("https://huggingface.co/")}
for k, v in out.items():
    open(f"/tmp/sig/{k}.txt", "w").write(v)
EOF
EVAL=$(< /tmp/sig/eval.txt) RUN=$(< /tmp/sig/run.txt) BASE=$(< /tmp/sig/base.txt) ADAPTER=$(< /tmp/sig/adapter.txt)
say "EVAL_COMMAND $EVAL"
say "RUN_COMMAND $RUN"
say "versions: $($PY -c 'import importlib.metadata as m; print(*(f"{p} {m.version(p)}" for p in ("torch", "transformers", "openai", "huggingface_hub")), sep="; ")' 2>&1)"

served() {  # does the server list this name yet
  $PY -c "import json, sys, urllib.request; d = json.load(urllib.request.urlopen(sys.argv[1] + '/v1/models', timeout=10)); sys.exit(sys.argv[2] not in [m['id'] for m in d['data']])" "$VLLM_SERVER_URL" "$1" 2> /dev/null
}
until served "$ADAPTER"; do
  (( $(left) > 3600 )) || { say "FAILED: the server did not list $ADAPTER in time"; exit 1; }
  sleep 15
done
say "SERVING $ADAPTER after $(( $(date +%s) - T0 )) s of client time"

run_eval() {  # model: the literal eval_command with --model replaced (the adapter) or as written (base)
  local model=$1 cmd=${EVAL/--model $BASE/--model $1} t s=0
  say "EVAL_START $model: $cmd"
  t=$(date +%s)
  bash -c "$cmd" < /dev/null || s=$?
  say "EVAL_END $model exit $s wall_minutes $($PY -c "print(round(($(date +%s) - $t) / 60, 1))")"
}
run_eval "$ADAPTER"
if (( $(left) > 3900 )); then run_eval "$BASE"; else say "DRAINED: base eval not started, $(left) s left"; fi
stop_server
say "EVALS_DONE"

# A few optimizer steps of run.command from the same checkout, on this job's idle GPU, the server stopped.
if (( $(left) > 1500 )); then
  say "TRAIN_START $RUN --max_steps=3 --report_to=none --output_dir=/tmp/wf-ckpt"
  t=$(date +%s) s=0
  timeout --kill-after=1m $(( $(left) - 120 )) bash -c "$RUN --max_steps=3 --report_to=none --output_dir=/tmp/wf-ckpt" \
    < /dev/null || s=$?
  say "TRAIN_END exit $s wall_minutes $($PY -c "print(round(($(date +%s) - $t) / 60, 1))")"
else
  say "DRAINED: training smoke not started, $(left) s left"
fi
say "ALL_DONE"
