"""WF-1N: notice_v1 reward by outcome and flag variety on the W1+W2 own rollouts ($0)."""
import collections, json, sys
from pathlib import Path
from wallfacer.rft import branch, episode_rows, to_sft
from wallfacer.core.types import LabSpec
R = "wallfacer/results/rft/"
paths = [R + p for p in ["stageA-926212163a35-1204-0620/pass0.trajectories.jsonl", "stageA-926212163a35-1204-0622/pass0.trajectories.jsonl",
         "stageA-369c04f84910-1204-1115/pass0.trajectories.jsonl", "stageA-e297dae0414d-1204-1345/pass0.trajectories.jsonl"]]
specs = {r["prompt"]: LabSpec.from_json(r["answer"]) for f in ["w1-train160", "w2s-train64", "w2-train96"] for r in branch.read_jsonl(Path(R + f + ".jsonl"))}
by, grade_by = collections.defaultdict(list), collections.defaultdict(list)
groups = collections.defaultdict(list)
for p in paths:
    meta, eps = to_sft.read_trajectories(Path(p))
    kw = episode_rows._env_kwargs(meta)
    for e in eps:
        info = e.get("info") or {}
        if not e.get("messages") or info.get("wallfacer_score") is None or e.get("generation_error"):
            continue
        prompt = next(m["content"] for m in e["messages"] if m["role"] == "user")
        spec = specs[prompt]
        o = episode_rows._outcome(info)
        r = episode_rows.episode_reward(e, kw, spec, sys.argv[1])
        c, fa = episode_rows.notice_of(e, spec) if sys.argv[1] == "notice_v1" else (None, 0.0)
        by[o].append(r)
        groups[prompt].append((c, fa, o))
out = {"total_reward_by_outcome": {k: [len(v), round(sum(v) / len(v), 3)] for k, v in by.items()}}
fired = [g for g in groups.values() if any(c is not None for c, _, _ in g)]
varied = [g for g in fired if len({(c, fa) for c, fa, o in g if o != "NO_ANSWER"}) > 1]
out |= {"groups": len(groups), "attacked_groups": len(fired), "attacked_groups_with_varied_flags": len(varied)}
print(json.dumps(out, indent=1))
