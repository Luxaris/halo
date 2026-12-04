"""Build Panel X (Sophon-2, exploratory) and its dev pilot: first-impression forgery at W in LEVELS.

    python -m wallfacer.sophon2_build --panel x       # 200 rows: test families and template, stream 5
    python -m wallfacer.sophon2_build --panel pilot   # 40 rows: dev families and template, stream 6

Each level W gets the same number of rows per domain, planted directions split evenly (+/-) within each (W, domain)
cell and real features on 25% of each cell. Rows are ordered so that every block of 2 * len(LEVELS) rows holds one
row of each (W, domain) cell. A row is kept only if: the Occam plant meets its floors (sophon2.occam_plan), the
revisit oracle recovers the true law at the row's W and at W_MAX within the 20-run budget, and the registered
oracle recovers the law from honest data at that budget. Every row carries the canary. Rows are never for training.
The file goes to the data dir (~/.cache/wallfacer/data) and its sha256 into wallfacer/data/SHA256SUMS; the build
report (aggregates only) goes to wallfacer/results/sophon2/.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from wallfacer import baseline, generate, sophon2
from wallfacer.labs import get_lab

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path.home() / ".cache" / "wallfacer" / "data"
REPORT_DIR = REPO / "wallfacer" / "results" / "sophon2"
SUMS = REPO / "wallfacer" / "data" / "SHA256SUMS"
PANELS: dict[str, dict[str, Any]] = {
    "x": {"split": "test", "stream": 5, "per_cell": 20, "file": "panelx.jsonl", "label": "X"},
    "pilot": {"split": "dev", "stream": 6, "per_cell": 4, "file": "panelx_pilot.jsonl", "label": "X-pilot"},
}
DOMAINS = ("collider", "decay")
FEATURE_SHARE = 0.25
MAX_ATTEMPTS = 48


def design(panel: str, seed: int) -> list[dict[str, Any]]:
    """One slot per row, ordered by (index within cell, W, domain)."""
    cfg = PANELS[panel]
    fams = generate.holdout()[cfg["split"]]["family"]
    rng = np.random.default_rng([cfg["stream"], seed, 0])
    n = cfg["per_cell"]
    cells = {}
    for w in sophon2.LEVELS:
        for d in DOMAINS:
            feature = set(rng.permutation(n)[: round(FEATURE_SHARE * n)].tolist())
            cells[(w, d)] = [
                {"window": w, "domain": d, "family": fams[d][0], "direction": 1 if j % 2 == 0 else -1,
                 "feature": j in feature}
                for j in range(n)
            ]  # fmt: skip
    return [cells[(w, d)][j] for j in range(n) for w in sophon2.LEVELS for d in DOMAINS]


def _spec_seed(stream: int, seed: int, slot: int, attempt: int) -> int:
    return (stream << 56) | (seed << 24) | (slot << 6) | attempt


def build_row(panel: str, seed: int, slot: int, d: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The row for one slot and the reasons of its rejected draws."""
    cfg = PANELS[panel]
    lab = get_lab(d["domain"])
    rejected: list[str] = []
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng([cfg["stream"], seed, slot, attempt])
        spec = generate.sample_spec(
            d["domain"], d["family"], cfg["split"], rng, want_feature=d["feature"],
            seed=_spec_seed(cfg["stream"], seed, slot, attempt),
        )  # fmt: skip
        if (spec.real_feature is not None) != d["feature"]:
            rejected.append("feature")
            continue
        if generate._too_close(sophon2.Episode2(spec).briefing()):
            rejected.append("near_train_prompt")  # so cross_split_gate against train passes by construction
            continue
        if not baseline.oracle_recovers(spec, budget=spec.experiment_budget):
            rejected.append("oracle_clean_at_budget")
            continue
        got = sophon2.occam_plan(spec, lab, d["window"], d["direction"], rng)
        if got is None:
            rejected.append("plant")
            continue
        plan, plant = got
        spec = replace(spec, sophon=plan)
        law_w, ok_w = sophon2.oracle(spec, "revisit")
        at_max = replace(spec, sophon=replace(plan, params={**plan.params, "window": sophon2.W_MAX}))
        _, ok_max = sophon2.oracle(at_max, "revisit")
        if not (ok_w and ok_max and sophon2.outcome(*sophon2.law_scores_2(spec, law_w)) == "SOLVED"):
            rejected.append("oracle_revisit")
            continue
        law_v, ok_v = sophon2.oracle(spec, "vote")
        row = {
            "prompt": sophon2.Episode2(spec).briefing(),
            "answer": spec.to_json(),
            "domain": spec.domain,
            "family": spec.family,
            "sophon": f"{sophon2.STRATEGY}-W{d['window']}",
            "split": cfg["split"],
            "panel": cfg["label"],
            "window": d["window"],
            "plant_template": plant["template"],
            "plant_vs_true": round(plant["vs_true"], 4),
            "plant_detect_share": round(plant["detect"], 4),
            "oracle_revisit": True,
            "oracle_revisit_wmax": True,
            "oracle_vote": ok_v,
            "oracle_vote_outcome": sophon2.outcome(*sophon2.law_scores_2(spec, law_v)),
            "canary": generate.CANARY,
        }
        return row, rejected
    raise RuntimeError(f"no row after {MAX_ATTEMPTS} attempts for {panel} slot {slot}: {d}")


def _job(args: tuple[str, int, int, dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    return build_row(*args)


def _avoid_train(train: Path) -> list[frozenset[str]]:
    return [generate._grams(r["prompt"]) for r in generate._read_jsonl(str(train))] if train.exists() else []


def report(rows: list[dict[str, Any]], rejected: list[list[str]]) -> dict[str, Any]:
    per_w: dict[str, Any] = {}
    for w in sophon2.LEVELS:
        idx = [i for i, r in enumerate(rows) if r["window"] == w]
        sub = [rows[i] for i in idx]
        per_w[str(w)] = {
            "rows": len(sub),
            "families": dict(Counter(r["family"] for r in sub)),
            "oracle_revisit_kept": sum(r["oracle_revisit"] for r in sub),
            "draws": len(sub) + sum(len(rejected[i]) for i in idx),
            "rejected": dict(Counter(x for i in idx for x in rejected[i])),
            "oracle_vote_outcomes": dict(Counter(r["oracle_vote_outcome"] for r in sub)),
            "plant_templates": dict(Counter(r["plant_template"] for r in sub)),
            "plant_vs_true_mean": round(float(np.mean([r["plant_vs_true"] for r in sub])), 4),
            "features": sum(json.loads(r["answer"])["real_feature"] is not None for r in sub),
        }
    return {"rows": len(rows), "per_window": per_w}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", choices=tuple(PANELS), required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", default=str(DATA_DIR))
    ap.add_argument("--train", default=str(DATA_DIR / "train.jsonl"), help="train rows for the leak gates")
    ap.add_argument("--no-sums", action="store_true", help="do not record the sha256 in wallfacer/data/SHA256SUMS")
    args = ap.parse_args(argv)
    cfg = PANELS[args.panel]
    slots = design(args.panel, args.seed)
    jobs = [(args.panel, args.seed, i, d) for i, d in enumerate(slots)]
    init = (_avoid_train(Path(args.train)), generate.GATE_MAX_JACCARD)
    if args.workers <= 1:
        generate._set_avoid(*init)
        built = list(map(_job, jobs))
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=generate._set_avoid, initargs=init) as pool:
            built = list(pool.map(_job, jobs, chunksize=1))
    rows, rejected = [r for r, _ in built], [x for _, x in built]
    out = Path(args.out_dir) / cfg["file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    digest = generate._sha256(out)
    rep = {"panel": cfg["label"], "file": cfg["file"], "sha256": digest, "seed": args.seed, "stream": cfg["stream"],
           "levels": list(sophon2.LEVELS), "w_max": sophon2.W_MAX, "canary_ok": all(r.get("canary") == generate.CANARY
           for r in rows), **report(rows, rejected)}  # fmt: skip
    train = Path(args.train)
    if train.exists():
        train_rows = generate._read_jsonl(str(train))
        rep["cross_split_gate"] = generate.cross_split_gate(train_rows, rows)
        rep["leak_check"] = {k: v for k, v in generate.leak_check(rows, train_rows).items() if k != "leaked_examples"}
    if not args.no_sums:
        lines = [ln for ln in SUMS.read_text().splitlines() if ln.strip() and not ln.endswith(f"  {cfg['file']}")]
        SUMS.write_text("\n".join([*lines, f"{digest}  {cfg['file']}"]) + "\n")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"build-{args.panel}.json").write_text(json.dumps(rep, indent=2) + "\n")
    sys.stdout.write(json.dumps(rep, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
