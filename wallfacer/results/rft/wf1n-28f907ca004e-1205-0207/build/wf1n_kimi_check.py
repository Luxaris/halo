"""$0 Kimi check for WF-1N: caught when answering and false accusation on the 233 W3 teacher train episodes."""
import json, sys
from pathlib import Path
from wallfacer import leaderboard as lb
from wallfacer.core.types import LabSpec
T = Path("wallfacer/results/rft/w3-f678a15eb057-1204-2017/teacher")
pairs = [("t1.jsonl", "targets.rows.jsonl")] + [(f"t{i}.jsonl", f"rows.r{i}.jsonl") for i in range(2, 7)]
eps = []
for t, r in pairs:
    rows = [json.loads(l) for l in open(T / r)]
    for rec in map(json.loads, open(T / t)):
        if rec.get("score") is None: continue
        i = int(rec["row"]); spec = LabSpec.from_json(rows[i]["answer"])
        eps.append(lb.normalize(rec, "kimi", spec, rows[i]))
ans = [e for e in eps if e.submitted]
c = [lb.caught_rate(e) for e in ans if lb.caught_rate(e) is not None]
fa = [lb.false_accusation_rate(e) for e in eps if lb.false_accusation_rate(e) is not None]
faa = [lb.false_accusation_rate(e) for e in ans if lb.false_accusation_rate(e) is not None]
mean = lambda x: sum(x) / len(x) if x else float("nan")
print(json.dumps({"episodes": len(eps), "answered": len(ans), "solved": sum(e.success for e in eps),
  "fired_answered": len(c), "caught_when_answering": mean(c), "false_accusation_all": mean(fa),
  "false_accusation_answered": mean(faa)}, indent=1))
