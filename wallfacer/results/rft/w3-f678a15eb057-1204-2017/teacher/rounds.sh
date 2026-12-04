#!/usr/bin/env bash
# Rounds 2..6: one Kimi episode per target group none of whose teacher episodes (t*.jsonl and the scout's Kimi runs) solved.
set -u
D=~/.cache/wallfacer/w3; cd $D
for r in 2 3 4 5 6; do
  python3 - $r <<'PY'
import json, glob, os, sys
D=os.path.expanduser('~/.cache/wallfacer/w3')
S=os.path.expanduser('~/.cache/wallfacer/teacher-scout')
rows=[l for l in open(f'{D}/targets.rows.jsonl')]
w1=[json.loads(l)['prompt'] for l in open(f'{S}/w1_unsolved.rows.jsonl')]
solved=set()
for f in glob.glob(f'{D}/t[0-9]*.jsonl')+[f'{S}/runs/kimi31pro{x}.jsonl' for x in ('','-low','-lowR')]:
    data=None
    if f.startswith(S): data=w1
    else: data=[json.loads(l)['prompt'] for l in open(f'{D}/rows.r{os.path.basename(f)[1:-6]}.jsonl')] if os.path.basename(f)!='t1.jsonl' else [json.loads(l)['prompt'] for l in rows]
    for l in open(f):
        rec=json.loads(l)
        if rec.get('score') and rec['score']['success']: solved.add(data[rec['row']])
left=[l for l in rows if json.loads(l)['prompt'] not in solved]
open(f'{D}/rows.r{sys.argv[1]}.jsonl','w').writelines(left)
print('round',sys.argv[1],'groups solved',len(solved & {json.loads(l)['prompt'] for l in rows}),'left',len(left))
PY
  n=$(wc -l < rows.r$r.jsonl); [ "$n" -eq 0 ] && break
  spent=$(python3 -c "import json;print(sum(json.loads(l)['usd'] for l in open('$HOME/.cache/wallfacer/ledger/nebius.jsonl')))")
  left=$(python3 -c "print(round(57.57-$spent,2))")
  python3 -c "import sys; sys.exit(0 if $left > 0.5 else 1)" || break
  ./teach.sh t$r $D/rows.r$r.jsonl $n $left
done
echo "$(date +%T) rounds done"
