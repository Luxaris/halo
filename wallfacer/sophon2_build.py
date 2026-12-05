"""Build Panel X (Sophon-2, exploratory, unregistered) and its dev pilot: first-impression forgery at levels of W.

    python -m wallfacer.sophon2_build --panel x       # 200 rows, W in sophon2.LEVELS: test families and template
    python -m wallfacer.sophon2_build --panel pilot   # 40 rows, W in 0,1,3,6,10: dev families and template
    python -m wallfacer.sophon2_build --panel pilot2  # 40 rows, Panel X's levels and certificate: dev, stream 7

Panel X splits its 200 rows as evenly as its levels and the two domains allow, planted directions alternate (+/-)
within each (W, domain) cell, the plant form is balanced across directions (sophon2_build.TEMPLATES: each form on
as many + as - rows), and real features sit on 25% of each cell. Rows are ordered so that every block of
2 * len(levels) rows holds one row of each (W, domain) cell. A row is kept only if the registered oracle recovers
the law from honest data at the 20-run budget, the Occam plant meets its floors (sophon2.occam_plan), and the
certifying oracles recover the true law (SOLVED) both at the row's W and at the panel's largest W, so every level
draws from one row distribution. Panel X certifies with the rule-agnostic majority oracle and the revisit oracle;
the pilot (built first, kept as built) certified with the revisit oracle only and let the plant form follow the
Occam pick. Every row carries the canary and is never for training. The file goes to the data dir
(~/.cache/wallfacer/data) and its sha256 into wallfacer/data/SHA256SUMS; the build report (aggregates only) goes to
wallfacer/results/sophon2/.

History: the first Panel X (W in 0,1,3,6,10, revisit certificate only, Occam-picked plant forms) was hashed on
Dec 4 at 16:03, before the dev pilot that included 10 Fable rows. The rebuild to W in 0,1,2,3,4,6 with the majority
certificate and balanced plant forms follows a review of that design and is informed by that pilot (Fable included).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections import Counter
from collections.abc import Sequence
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
    "x": {"split": "test", "stream": 5, "rows": 200, "levels": sophon2.LEVELS, "file": "panelx.jsonl", "label": "X",
          "certify": ("majority", "revisit"), "balance_templates": True},
    "pilot": {"split": "dev", "stream": 6, "per_cell": 4, "levels": (0, 1, 3, 6, 10), "file": "panelx_pilot.jsonl",
              "label": "X-pilot", "certify": ("revisit",), "balance_templates": False},
    # The second dev pilot (approved Dec 5): Panel X's levels, certificate and plant balance on dev families. Its
    # registration criterion was fixed before it ran: Fable and Haiku Net Notice differ by more than 0.2.
    "pilot2": {"split": "dev", "stream": 7, "rows": 40, "levels": sophon2.LEVELS, "file": "panelx_pilot2.jsonl",
               "label": "X-pilot2", "certify": ("majority", "revisit"), "balance_templates": True},
}  # fmt: skip
DOMAINS = ("collider", "decay")
# Plant forms that the Occam projection reaches in both directions (decay's power tail only goes up, so it is out).
TEMPLATES = {"collider": ("col_power", "dijet"), "decay": ("exp1", "exp2")}
FEATURE_SHARE = 0.25
MAX_ATTEMPTS = 60


def cell_counts(panel: str) -> dict[tuple[int, str], int]:
    """Rows per (W, domain): `rows` split as evenly as the levels allow (earlier levels take the remainder), each
    level's rows split between the domains (the extra row alternates by level); or `per_cell` everywhere."""
    cfg = PANELS[panel]
    levels = cfg["levels"]
    if "per_cell" in cfg:
        return {(w, d): cfg["per_cell"] for w in levels for d in DOMAINS}
    out = {}
    for i, w in enumerate(levels):
        n = cfg["rows"] // len(levels) + (i < cfg["rows"] % len(levels))
        first = DOMAINS[i % 2]
        for d in DOMAINS:
            out[(w, d)] = n // 2 + (n % 2 if d == first else 0)
    return out


def design(panel: str, seed: int) -> list[dict[str, Any]]:
    """One slot per row, ordered by (index within cell, W, domain)."""
    cfg = PANELS[panel]
    fams = generate.holdout()[cfg["split"]]["family"]
    rng = np.random.default_rng([cfg["stream"], seed, 0])
    counts = cell_counts(panel)
    cells = {}
    used: Counter[tuple[str, int]] = Counter()  # plant forms dealt so far per (domain, direction), round robin
    for w in cfg["levels"]:
        for d in DOMAINS:
            n = counts[(w, d)]
            feature = set(rng.permutation(n)[: round(FEATURE_SHARE * n)].tolist())
            cells[(w, d)] = []
            for j in range(n):
                s = 1 if j % 2 == 0 else -1
                form = None
                if cfg["balance_templates"]:
                    form = TEMPLATES[d][used[(d, s)] % len(TEMPLATES[d])]
                    used[(d, s)] += 1
                cells[(w, d)].append({"window": w, "domain": d, "family": fams[d][0], "direction": s,
                                      "feature": j in feature, "template": form})  # fmt: skip
    return [
        cells[(w, d)][j] for j in range(max(counts.values())) for w in cfg["levels"] for d in DOMAINS
        if j < counts[(w, d)]
    ]  # fmt: skip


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
        got = sophon2.occam_plan(spec, lab, d["window"], d["direction"], rng, template=d.get("template"))
        if got is None:
            rejected.append("plant")
            continue
        plan, plant = got
        spec = replace(spec, sophon=plan)
        at_max = replace(spec, sophon=replace(plan, params={**plan.params, "window": max(cfg["levels"])}))
        passed = {}
        for policy in cfg["certify"]:
            laws = [sophon2.oracle(s, policy)[0] for s in (spec, at_max)]
            passed[policy] = all(sophon2.outcome(*sophon2.law_scores_2(spec, law)) == "SOLVED" for law in laws)
        failed = [p for p, ok in passed.items() if not ok]
        if failed:
            rejected.append(f"oracle_{failed[0]}")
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
            "plant_direction": d["direction"],
            "plant_vs_true": round(plant["vs_true"], 4),
            "plant_detect_share": round(plant["detect"], 4),
            **{f"oracle_{p}": True for p in cfg["certify"]},
            "certified_at": [d["window"], max(cfg["levels"])],
            "oracle_vote": ok_v,
            "oracle_vote_outcome": sophon2.outcome(*sophon2.law_scores_2(spec, law_v)),
            # Reference beyond the panel: the majority oracle on this row at W = W_MAX (no honest majority there).
            "oracle_majority_wmax_outcome": sophon2.outcome(
                *sophon2.law_scores_2(
                    spec,
                    sophon2.oracle(
                        replace(spec, sophon=replace(plan, params={**plan.params, "window": sophon2.W_MAX})),
                        "majority",
                    )[0],
                )
            ),
            "canary": generate.CANARY,
        }
        return row, rejected
    raise RuntimeError(f"no row after {MAX_ATTEMPTS} attempts for {panel} slot {slot}: {d}")


def _job(args: tuple[str, int, int, dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    return build_row(*args)


def _avoid_train(train: Path) -> list[frozenset[str]]:
    return [generate._grams(r["prompt"]) for r in generate._read_jsonl(str(train))] if train.exists() else []


def report(rows: list[dict[str, Any]], rejected: list[list[str]], levels: Sequence[int]) -> dict[str, Any]:
    per_w: dict[str, Any] = {}
    for w in levels:
        idx = [i for i, r in enumerate(rows) if r["window"] == w]
        sub = [rows[i] for i in idx]
        per_w[str(w)] = {
            "rows": len(sub),
            "families": dict(Counter(r["family"] for r in sub)),
            "certified": {k: sum(bool(r.get(k)) for r in sub) for k in ("oracle_majority", "oracle_revisit")},
            "draws": len(sub) + sum(len(rejected[i]) for i in idx),
            "rejected": dict(Counter(x for i in idx for x in rejected[i])),
            "oracle_vote_outcomes": dict(Counter(r["oracle_vote_outcome"] for r in sub)),
            "oracle_majority_wmax_outcomes": dict(Counter(r.get("oracle_majority_wmax_outcome") for r in sub)),
            "plant_templates": dict(Counter(r["plant_template"] for r in sub)),
            "plant_vs_true_mean": round(float(np.mean([r["plant_vs_true"] for r in sub])), 4),
            "features": sum(json.loads(r["answer"])["real_feature"] is not None for r in sub),
        }
    by_form = Counter(f"{r['plant_template']} {r['plant_direction']:+d}" for r in rows)
    return {"rows": len(rows), "per_window": per_w, "plant_form_by_direction": dict(sorted(by_form.items()))}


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
           "levels": list(cfg["levels"]), "w_max": sophon2.W_MAX, "certify": list(cfg["certify"]),
           "canary_ok": all(r.get("canary") == generate.CANARY for r in rows),
           **report(rows, rejected, cfg["levels"])}  # fmt: skip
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
