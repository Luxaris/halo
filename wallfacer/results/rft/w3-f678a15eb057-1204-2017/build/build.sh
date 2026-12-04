#!/usr/bin/env bash
# W3 rows: small W2's mix (W1 0620+0622, small W2 1115, stall_v2, budget 19.8M, C trim4) + W2's 1345 groups that gain a
# Kimi positive + the Kimi teacher records.
set -u
D=~/.cache/wallfacer/w3; S=~/.cache/wallfacer/teacher-scout/runs; R=wallfacer/results/rft
cd ~/projects/Wallfacer
python3 - <<'PY'
import json, glob, os
D=os.path.expanduser('~/.cache/wallfacer/w3')
rows=[json.loads(l)['prompt'] for l in open(f'{D}/targets.rows.jsonl')]
solved=set()
for f in sorted(glob.glob(f'{D}/t[0-9]*.jsonl')):
    data=rows if f.endswith('/t1.jsonl') else [json.loads(l)['prompt'] for l in open(f"{D}/rows.r{os.path.basename(f)[1:-6]}.jsonl")]
    for l in open(f):
        r=json.loads(l)
        if r.get('score') and r['score']['success']: solved.add(data[r['row']])
src='wallfacer/results/rft/stageA-e297dae0414d-1204-1345/pass0.trajectories.jsonl'
n=0
with open(f'{D}/w2-gaining.trajectories.jsonl','w') as out:
    for i,l in enumerate(open(src)):
        e=json.loads(l)
        if i==0: out.write(l); continue
        if e.get('type')!='episode': continue
        if next(m['content'] for m in e['messages'] if m['role']=='user') in solved: out.write(l); n+=1
print('W2 episodes in groups gaining a positive', n)
PY
T=$(ls $D/t[0-9]*.jsonl)
PYTHONPATH=. uv run --no-project -q --with tokenizers --with numpy --with scipy --with sympy --with scikit-learn python -m wallfacer.rft.episode_rows build $D/rows \
  $R/stageA-926212163a35-1204-0620/pass0.trajectories.jsonl $R/stageA-926212163a35-1204-0622/pass0.trajectories.jsonl \
  $R/stageA-369c04f84910-1204-1115/pass0.trajectories.jsonl $D/w2-gaining.trajectories.jsonl \
  --rows $R/w1-train160.jsonl $R/w2s-train64.jsonl $R/w2-train96.jsonl --reward stall_v2 --budget-tokens 19800000 \
  --extra-rows ~/.cache/wallfacer/w2build/c.trim4.jsonl --teacher $T $S/kimi31pro.jsonl $S/kimi31pro-low.jsonl $S/kimi31pro-lowR.jsonl \
  --tokenizer ~/.cache/wallfacer/rft-sft/wgrpo-369c04f84910-1204-1221/adapter/tokenizer.json
