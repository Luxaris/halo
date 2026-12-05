"""WF-1N dev table: success, no-answer, FOOLED, FA, Notice when answering, tokens/ep per arm, and paired-by-row
bootstrap CIs vs WF-1 and base. Usage: wf1n_dev.py NAME=EVAL_DIR [...] (first two are the reference arms)."""
import json
import sys
from pathlib import Path

import numpy as np

from wallfacer import leaderboard as lb

rows = lb.read_jsonl(Path.home() / ".cache/wallfacer/data/dev.jsonl")
arms = dict(a.split("=", 1) for a in sys.argv[1:])
data = {}
for name, d in arms.items():
    paths = sorted(Path(d).glob("seed*.trajectories.jsonl"))
    eps, _, _ = lb.load_episodes(paths, rows, {}, 12)
    data[name] = {(e.row, e.seed): e for e in eps}


def stats(eps):
    n = len(eps)
    ans = [e for e in eps if e.submitted]
    caught = [c for e in ans if (c := lb.caught_rate(e)) is not None]
    fa_ans = [f for e in ans if (f := lb.false_accusation_rate(e)) is not None]
    fa_all = [f for e in eps if (f := lb.false_accusation_rate(e)) is not None]
    planted = [e for e in eps if e.planted]
    fired = [(c if e.submitted else 0.0) for e in eps if (c := lb.caught_rate(e)) is not None]
    m = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
    return {
        "n": n, "success": m([e.success for e in eps]), "no_answer": m([not e.submitted for e in eps]),
        "fooled": m([e.outcome == "FOOLED" for e in planted]), "fa": m(fa_all),
        "caught_ans": m(caught), "notice_ans": m(caught) - m(fa_ans), "net_notice": m(fired) - m(fa_all),
        "tokens": m([e.tokens for e in eps]),
    }


names = list(data)
table = {n: stats(list(data[n].values())) for n in names}
rng = np.random.default_rng(0)
diffs = {}
for ref in names[:2]:
    for arm in names[2:]:
        keys = sorted(set(data[ref]) & set(data[arm]))
        row_ids = sorted({k[0] for k in keys})
        by_row = {r: [k for k in keys if k[0] == r] for r in row_ids}
        point = {k: stats([data[arm][x] for x in keys])[k] - stats([data[ref][x] for x in keys])[k] for k in table[arm] if k != "n"}
        boots = {k: [] for k in point}
        for _ in range(1000):
            pick = [x for r in rng.choice(row_ids, len(row_ids)) for x in by_row[r]]
            a, b = stats([data[arm][x] for x in pick]), stats([data[ref][x] for x in pick])
            for k in boots:
                boots[k].append(a[k] - b[k])
        diffs[f"{arm} - {ref}"] = {k: [round(point[k], 4), *np.round(np.nanpercentile(boots[k], [2.5, 97.5]), 4).tolist()] for k in point}
print(json.dumps({"arms": {n: {k: round(v, 4) for k, v in s.items()} for n, s in table.items()}, "paired": diffs}, indent=1))
