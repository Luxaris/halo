#!/usr/bin/env bash
# WF-1N step 2: rescore W1 + small W2 + W2 own rollouts and Route C under notice_v1 ($0, CPU).
set -eu
export OMP_NUM_THREADS=1 PYTHONPATH=.
cd ~/projects/Wallfacer
O=~/.cache/wallfacer/wf1n; C=~/.cache/wallfacer/route-c/branch-5fcee5937e61-1204-0610; R=wallfacer/results/rft; T=$R/w3-f678a15eb057-1204-2017/teacher
UV="uv run --no-project -q --with tokenizers --with numpy --with scipy --with sympy --with scikit-learn --with pyyaml python"
mkdir -p $O/c $O/rows
$UV -m wallfacer.rft.branch score $C/prefixes.jsonl $O/c --completions $C/completions.jsonl --reward notice_v1 --forced-positives > $O/c.log 2>&1
$UV -m wallfacer.rft.episode_rows build $O/rows \
  $R/stageA-926212163a35-1204-0620/pass0.trajectories.jsonl $R/stageA-926212163a35-1204-0622/pass0.trajectories.jsonl \
  $R/stageA-369c04f84910-1204-1115/pass0.trajectories.jsonl $R/stageA-e297dae0414d-1204-1345/pass0.trajectories.jsonl \
  --rows $R/w1-train160.jsonl $R/w2s-train64.jsonl $R/w2-train96.jsonl --reward notice_v1 --advantage mean \
  --budget-tokens ${BUDGET:-19800000} --teacher $T/t[1-6].jsonl --teacher-own-rate --teacher-min-notice 0.5 \
  --tokenizer ~/.cache/wallfacer/rft-sft/wgrpo-369c04f84910-1204-1221/adapter/tokenizer.json \
  --extra-centred $O/c/rows.jsonl --extra-keep 4 > $O/rows.log 2>&1
echo DONE
