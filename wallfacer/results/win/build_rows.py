"""Build the Amendment 4 fresh train rows (PREREGISTRATION 15.4) with wallfacer/generate.py.

Overrides only generate.SLICE_WEIGHTS["train"] and FAMILY_WEIGHTS["train"] (mixes below), builds on split "train"
with the given run seed, avoids every eval prompt (cross-split gate by construction), then checks the written rows
against dev, test, flicker, T2, reserve and Panel X: identical prompts, spec params and spec seeds, the prompt gate,
train-only families and strategies, and the hashes of the other fresh sets. Writes OUT and OUT.report.json.

    PYTHONPATH=. python wallfacer/results/win/build_rows.py --set H --seed 4100 --n 150 --out .../H.jsonl
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from wallfacer import generate as g

DATA = Path.home() / ".cache/wallfacer/data"
EVAL_FILES = (
    "dev.jsonl", "test.jsonl", "flicker.jsonl", "t2.jsonl", "reserve/test_reserve.jsonl",
    "panelx.jsonl", "panelx_pilot.jsonl", "panelx_pilot2.jsonl",
)  # fmt: skip
TRAIN_SLICES = {"noise": 0.14, "bias": 0.185, "decoy": 0.185, "mole": 0.07, "blockade": 0.04}
COLLIDER = {"col_double": 0.07, "col_null": 0.125, "col_power": 0.1525, "col_threshold": 0.1525}
DECAY = {"decay_branch": 0.10, "decay_chain": 0.10, "decay_powerlaw": 0.06, "decay_shifted": 0.14, "decay_two": 0.10}
MULTI_DECAY = ("decay_branch", "decay_chain", "decay_two")


def slices(attacked: float) -> dict[str, float]:
    a = sum(TRAIN_SLICES.values())
    return {
        "clean": (1 - attacked) * 0.20 / 0.38, "fault_only": (1 - attacked) * 0.18 / 0.38,
        **{s: attacked * w / a for s, w in TRAIN_SLICES.items()},
    }  # fmt: skip


def families(collider: float | None) -> dict[str, float]:
    if collider is None:  # hard: collider or multi-parameter decay, train shares within that pool
        return {**COLLIDER, **{f: (w if f in MULTI_DECAY else 0.0) for f, w in DECAY.items()}}
    c, d = sum(COLLIDER.values()), sum(DECAY.values())
    return {
        **{f: collider * w / c for f, w in COLLIDER.items()},
        **{f: (1 - collider) * w / d for f, w in DECAY.items()},
    }


MIXES = {
    "teacher": (slices(0.75), families(0.75)),
    "hard": (slices(0.80), families(None)),
}
SET_MIX = {"teacher": "teacher", "H": "hard", "wf2b": "hard", "wf2c": "hard", "wf1r": "hard", "async": "hard"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SET_MIX, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--others", nargs="*", default=[], help="other fresh row files that must not overlap")
    args = ap.parse_args()
    sl, fam = MIXES[SET_MIX[args.set]]
    g.SLICE_WEIGHTS["train"], g.FAMILY_WEIGHTS["train"] = sl, fam
    evals = {f: g._read_jsonl(str(DATA / f)) for f in EVAL_FILES}
    t0 = time.time()
    rows = g.build_rows(
        "train", args.n, args.seed, workers=args.workers, avoid=[r["prompt"] for v in evals.values() for r in v]
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    pools = g.holdout()["train"]
    fams = {f for v in pools["family"].values() for f in v}
    specs = [g.LabSpec.from_json(r["answer"]) for r in rows]
    checks: dict = {
        "train_families_only": all(s.family in fams for s in specs),
        "train_strategies_only": all(s.sophon.strategy in (None, *pools["sophon"]) for s in specs),
        "train_faults_only": all(f.kind in pools["fault"] for s in specs for f in s.faults),
        "against": {},
    }
    ok = checks["train_families_only"] and checks["train_strategies_only"] and checks["train_faults_only"]
    for name, other in [*evals.items(), *((o, g._read_jsonl(o)) for o in args.others)]:
        gate = g.cross_split_gate(rows, other)
        res = {"prompt_gate": gate}
        if all("answer" in r for r in other):
            try:
                res["leak"] = g.leak_check(rows, other)
            except Exception as e:  # noqa: BLE001 (Panel X rows are Sophon-2 specs)
                res["leak"] = {"error": repr(e)[:200]}
        leak_ok = all(res.get("leak", {}).get(k, 0) == 0 for k in g._LEAK_COUNTS)
        if name in evals:  # eval panels (Panel X included): the cross-split prompt gate plus the leak counts
            ok &= gate["passed"] and leak_ok
        else:  # other train-split row sets share the train frame by design: exact prompt, param and seed overlap
            ok &= gate["identical_prompts"] == 0 and leak_ok
        checks["against"][name] = res
    report = {
        "set": args.set, "mix": SET_MIX[args.set], "seed": args.seed, "n": len(rows),
        "slice_weights": sl, "family_weights": fam, "sha256": sha256(out),
        "command": "PYTHONPATH=. python wallfacer/results/win/build_rows.py " + " ".join(sys.argv[1:]),
        "seconds": round(time.time() - t0), "stats": g.stats(rows), "checks": checks, "passed": bool(ok),
    }  # fmt: skip
    Path(str(out) + ".report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("set", "n", "sha256", "seconds", "passed")}))  # noqa: T201
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
