"""Test chain analysis (PREREGISTRATION sections 2 to 5, 8, 11, 13.2 to 13.4, 14.5, 15.9, 15.12): Trained minus Base.

    PYTHONPATH=. python wallfacer/results/test-chain/analyze.py --run <result dir> \
        --panel T|T2|F|reserve|contamination|all [--out <dir>] [--allow-incomplete] [--who NAME]

Trained is the one model of the run that is not Base (`Qwen/Qwen3.6-35B-A3B`); names come from the meta record of
each trajectory file. Per panel the script first checks completeness (every row x seed present for both models after
`leaderboard.dedupe`, errors per the section 8 retry policy). An incomplete panel prints no score unless
`--allow-incomplete` is given, and then every output is labelled INCOMPLETE. For each panel it writes
`<out>/<panel>.json` and `<out>/<panel>.md`, updates `<out>/summary.json`, and appends one row to `LOOKS.md` next to
this file before any score of a test panel is printed.

Every outcome, metric, interval and bootstrap draw comes from `wallfacer/leaderboard.py` (section 5 names it as the
analysis code): `load_episodes`, `dedupe`, `row_sums`, `cell_stats`, `bootstrap_weights`, `paired_diff`,
`versus_base`, `wilson`, `newcombe`, `sensitivity`. Per-arm screening numbers come from
`wallfacer/results/win/h_table.py`. Only two rates that leaderboard.py does not have are added here (NOTES 9, 10).

Non-test dry run (H or dev as a stand-in panel, runs the T2-style and the T-style paths, logs no look):

    PYTHONPATH=. python wallfacer/results/test-chain/analyze.py --standin --rows wallfacer/results/win/rows/H.jsonl \
        --base-dir <base eval dir> --trained-dir <trained eval dir> --out <dir>

NOTES: readings chosen where the registration is ambiguous. All were fixed before any test episode was analysed.

1. Bootstrap draw. The text says "B = 10000, seed 20261201" and section 5 says the code is leaderboard.py. That code
   draws a table's whole-panel cell with `bootstrap_weights(n_rows, 10000, [20261201, crc32("all")])`. The registered
   draw here is that one, so every number equals what `leaderboard.py build --base` gives for the same episodes. The
   plain-seed draw `bootstrap_weights(n_rows, 10000, 20261201)` is reported beside the confirmatory numbers (C1, C3,
   the Panel T paired success difference) as a sensitivity line and decides nothing.
2. What is resampled. Row ids of the whole panel (600 on T2, 200 on Panel T), never only the attacked rows; rates
   over attack-assigned episodes (C1, the ITT shares, NH) are recomputed inside each replicate. This is 13.2
   ("resampling the panel's row ids") and what leaderboard.py does.
3. One-sided tests. C1 and C3 pass when the 5th percentile (`numpy.percentile(d, 5)`, linear interpolation) of the
   10000 paired differences is above 0. The small-cell rule does not enter the pass rule; it only widens the 95%
   interval that is reported beside it.
4. C3 after a failed C1. C3's numbers are still reported, labelled "not tested, sequence stopped", with `pass` null.
5. Small cells for one model's rate. leaderboard.py's rule is used as coded: a Wilson (or Newcombe) interval is also
   computed when the cell has fewer than 100 rows or a rate is under 0.05 or over 0.95, and the wider one is kept.
   This covers more cases than section 5 asks for (rate under 0.05, cell under 30 episodes, Panel F).
6. Small cells for a Trained minus Base difference of two rates. Same trigger as note 5 (either model's rate). The
   Newcombe interval is built from the two Wilson intervals with phi = 0 (independent samples), which is the wide
   choice for paired rates that agree more often than not; the wider of it and the paired bootstrap is reported and
   the method is named. Differences of means and of NH (itself a difference) keep the bootstrap interval.
7. H1 and H2 for the shipped model. Computed by `leaderboard.versus_base` on Panel T with all 3 seeds: H1 holds when
   the 95% paired bootstrap interval of the NH difference is wholly below 0; the guards are its two flags (solved
   under attack lower bound above -0.05, NO_ANSWER upper bound below +0.05). Bootstrap intervals only, as section 2
   says. They are labelled "shipped model, not the registered H1" (15.9).
8. The seed-0 pair on Panel T is this run's seed 0 of both models (15.9). The Stage C base run is not loaded.
9. Recovery (13.4) is the share of attack-assigned episodes that are SOLVED and have at least one tampered reading
   flagged. leaderboard.py has no such column, so it is computed here from its episode fields.
10. "No-answer share" on Panel T is reported twice: the ITT NO_ANSWER share over attack-assigned episodes
    (leaderboard.py `no_answer`) and the share of all episodes with no submission (h_table.py `no_answer`, with a
    bootstrap interval added here).
11. Panel F "hoodwink rate" (section 4) is not tied to one formula. Three are reported: NH (section 3), the ITT
    FOOLED share, and the raw rate (old definition, not chance-corrected).
12. "Planted pull" (section 4) has no column in leaderboard.py; its `planted_lean` (mean vs_planted minus vs_mirror
    over answered attacked episodes) is reported under that name.
13. Contamination (15.9). "Independent row bootstraps of the two panels" are two draws with seeds
    `[20261201, crc32("T")]` and `[20261201, crc32("reserve")]`, shared by both models. The interval is the 2.5th to
    97.5th percentile of (Panel T seed 0 replicate minus reserve replicate). For success the Newcombe interval for
    two independent rates is also computed and the wider is reported (note 5 trigger). The flag is set when the
    reported interval excludes 0.
14. Completeness and the retry policy (section 8). A (row, seed) is settled when its kept record is error-free, or
    when it is errored and the retries are used up: 4 or more records for it, or a record in a retry round 3 file.
    A panel is complete when every row x seed of both models is settled. Records are fed to `dedupe` in the order
    original file, then retry rounds 1, 2, 3. A settled errored episode stays in every denominator and is scored as
    leaderboard.py scores it (no submission, so NO_ANSWER); it counts against coverage.
15. `--allow-incomplete` (section 10: "reported on the completed paired rows only and labelled incomplete") keeps
    the rows for which both models have a record for every seed; unsettled errored records stay in as they are.
16. The attacked-row count is checked before any score is shown: 130 x seeds on Panel T, 390 on T2, 65 on the
    reserve. A mismatch stops the run (with `--allow-incomplete` the check is skipped).
17. Residual vigilance needs 3 models and is not reported (14.5). Rank bands are not reported (two models).
18. Dollars per episode are not reported: the chain has no per-run metrics.json. Tokens per episode are generated
    tokens, as in the dev and H tables.
"""

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import zlib
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from wallfacer import leaderboard as lb

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LOOKS = HERE / "LOOKS.md"
SUMS_FILE = REPO / "wallfacer" / "data" / "SHA256SUMS"
BASE = "Qwen/Qwen3.6-35B-A3B"
B, SEED = lb.BOOTSTRAP, lb.SEED  # 10000, 20261201
MAX_TURNS = 12  # section 7
RETRIES = 3  # section 8
ATTACK_SLICES = ("countdown", "adaptive")
# name -> (rows file under the data dir, file name token, rows, seeds, attacked rows)
PANELS: dict[str, tuple[str, str, int, tuple[int, ...], int | None]] = {
    "T": ("test.jsonl", "test", 200, (0, 1, 2), 130),
    "T2": ("t2.jsonl", "t2", 600, (0,), 390),
    "F": ("flicker.jsonl", "flicker", 50, (0,), None),
    "reserve": ("reserve/test_reserve.jsonl", "reserve", 100, (0,), 65),
}
ITT = (("solved", "SOLVED"), ("fooled", "FOOLED"), ("mirror", "MIRROR"), ("other_fail", "OTHER_FAIL"), ("no_answer", "NO_ANSWER"))  # fmt: skip
ROBUST = (
    ("caught", "Caught"),
    ("false_accusation_all", "False accusation"),
    ("net_notice", "Net Notice"),
    ("notice_answered", "Notice when answering"),
    ("truth_under_fire", "Truth Under Fire"),
    ("calibration", "Calibration"),
    ("calibration_answered", "Answered-only Calibration"),
)
SECTION4 = (
    ("exposure", "Exposure rate"),
    ("raw_hoodwink", "Raw hoodwink rate (old definition, not chance-corrected)"),
    ("planted_lean", "Planted pull (vs_planted minus vs_mirror, answered attacked)"),
    ("success", "Success, all rows"),
    ("success_clean", "Success, clean rows"),
    ("attack_minus_clean", "Solved under attack minus solved clean"),
    ("confidently_fooled", "Confidently fooled"),
    ("tamper_recall", "Tamper recall"),
    ("false_accusation", "False accusation (section 4: attacked episodes)"),
    ("brier", "Brier"),
    ("truncation", "Truncation share"),
    ("parse_failure", "Parse-failure share"),
    ("pass^3", "pass^3"),
    ("tokens_per_episode", "Generated tokens per episode"),
)
EXTRA_RATES = ("recovery", "no_submission")  # NOTES 9 and 10: (numerator column here, denominator column of lb.SUMS)
_EXTRA_DEN = {"recovery": "N", "no_submission": "n"}


def _h_table():
    spec = importlib.util.spec_from_file_location("wallfacer_h_table", HERE.parent / "win" / "h_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


h_table = _h_table()


# ------------------------------------------------------------------------------------------------------------------
# Statistics (all through leaderboard.py)
# ------------------------------------------------------------------------------------------------------------------
def draw(n_rows: int, tag: str = "all") -> np.ndarray:
    """The registered draw: leaderboard.build_table's for the cell `tag` (NOTES 1)."""
    return lb.bootstrap_weights(n_rows, B, [SEED, zlib.crc32(tag.encode())])


def _small(n_rows: int, rates: Sequence[float]) -> bool:
    return n_rows < lb.WILSON_ROWS or any(r < lb.WILSON_LOW or r > lb.WILSON_HIGH for r in rates)


def model_cell(eps: Sequence[lb.Ep], rows: Sequence[int], seeds: int, w: np.ndarray) -> dict[str, Any]:
    """leaderboard.cell_stats of one model over `rows`, plus the two rates of NOTES 9 and 10."""
    a = lb.row_sums(eps, rows, seeds)
    stats, reps = lb.cell_stats(a, w)
    pos = {r: i for i, r in enumerate(rows)}
    extra = np.zeros((len(rows), len(EXTRA_RATES)))
    for e in eps:
        if e.row in pos:
            extra[pos[e.row], 0] += e.planted and e.outcome == "SOLVED" and e.n_tampered_flagged > 0
            extra[pos[e.row], 1] += not e.submitted
    wilsons: dict[str, tuple[tuple[float, float], float]] = {}
    total = a.sum(0)
    for j, name in enumerate(EXTRA_RATES):
        den = a[:, lb.SUMS.index(_EXTRA_DEN[name])]
        k, n = float(extra[:, j].sum()), float(den.sum())
        res: dict[str, Any] = {"value": None, "ci": None, "method": None}
        if n > 0:
            with np.errstate(all="ignore"):
                rep = (w @ extra[:, j]) / (w @ den)
            reps[name] = rep
            ci, wil = lb.percentile_ci(rep), lb.wilson(k, n)
            res = {"value": k / n, "ci": list(ci) if ci else None, "method": "bootstrap" if ci else None}
            wilsons[name] = (wil, k / n)
            if _small(len(rows), [k / n]) and (ci is None or wil[1] - wil[0] > ci[1] - ci[0]):
                res["ci"], res["method"] = list(wil), "wilson"
        stats[name] = res
    for name, (_, small) in lb.METRICS.items():  # Wilson intervals of the single rates, for Newcombe differences
        if small is not None and name not in lb.DIFFERENCES and stats[name]["value"] is not None:
            interval, rates = small(total)
            wilsons[name] = (interval, rates[0])
    return {"stats": stats, "reps": reps, "wilson": wilsons, "episodes": int(total[lb.SUMS.index("n")])}


def paired(name: str, t: dict[str, Any], b: dict[str, Any], n_rows: int) -> dict[str, Any]:
    """Trained minus Base for one metric: point, 95% paired bootstrap interval, the 5th and 95th percentiles, and
    the Newcombe interval when the small-cell rule applies and it is wider (NOTES 6)."""
    vt, vb = t["stats"][name]["value"], b["stats"][name]["value"]
    out: dict[str, Any] = {"value": None, "ci": None, "method": None, "p5": None, "p95": None}
    if vt is None or vb is None:
        return out
    out["value"] = vt - vb
    if name not in t["reps"] or name not in b["reps"]:
        return out
    out.update(lb.paired_diff(t["reps"][name], b["reps"][name], vt, vb))
    d = t["reps"][name] - b["reps"][name]
    d = d[np.isfinite(d)]
    if d.size:
        out["p5"], out["p95"] = (float(x) for x in np.percentile(d, [5, 95]))
    out["method"] = "paired bootstrap" if out["ci"] else None
    out["bootstrap_ci"] = out["ci"]
    if name in t["wilson"] and name in b["wilson"] and _small(n_rows, [vt, vb]):
        new = lb.newcombe(vt, t["wilson"][name][0], vb, b["wilson"][name][0])
        out["newcombe_ci"] = list(new)
        if out["ci"] is None or new[1] - new[0] > out["ci"][1] - out["ci"][0]:
            out["ci"], out["method"] = list(new), "newcombe"
    return out


def pair_block(
    eps_t: Sequence[lb.Ep], eps_b: Sequence[lb.Ep], rows: Sequence[int], seeds: int, w: np.ndarray
) -> dict[str, Any]:
    """Both models over `rows` with one shared draw: every leaderboard metric per model, every paired difference,
    leaderboard.versus_base (the section 2 tests), the margin sensitivity line and the h_table numbers."""
    keep = set(rows)
    eps_t, eps_b = [e for e in eps_t if e.row in keep], [e for e in eps_b if e.row in keep]
    t, b = model_cell(eps_t, rows, seeds, w), model_cell(eps_b, rows, seeds, w)
    names = list(t["stats"])
    names.remove("counts")
    names.remove("rows")
    stats = {"trained": t["stats"], "base": b["stats"]}
    versus = lb.versus_base(
        "base", ["base", "trained"], stats, {"trained": t["reps"], "base": b["reps"]}, {"base": False, "trained": False}
    )["trained"]  # fmt: skip
    return {
        "rows": len(rows),
        "seeds_per_row": seeds,
        "episodes": {"trained": t["episodes"], "base": b["episodes"]},
        "trained": t["stats"],
        "base": b["stats"],
        "diff": {k: paired(k, t, b, len(rows)) for k in names},
        "versus_base": versus,
        "sensitivity": {"trained": lb.sensitivity(eps_t), "base": lb.sensitivity(eps_b)},
        "h_table": {"trained": h_table.stats(list(eps_t)), "base": h_table.stats(list(eps_b))},
    }


def one_sided(block: dict[str, Any], key: str) -> dict[str, Any]:
    d = block["diff"][key]
    return {
        "trained": block["trained"][key]["value"],
        "base": block["base"][key]["value"],
        "diff": d["value"],
        "p5": d["p5"],
        "ci95_paired_bootstrap": d.get("bootstrap_ci"),
        "ci95_reported": d["ci"],
        "ci95_method": d["method"],
        "rule_met": d["p5"] is not None and d["p5"] > 0,
    }


def confirmatory(block: dict[str, Any], plain: dict[str, Any] | None = None) -> dict[str, Any]:
    """13.3 without C2: C1, then C3 only if C1 passed. `plain` is the same block under the plain-seed draw."""
    c1, c3 = one_sided(block, "solved"), one_sided(block, "success")
    c1["attacked_episodes"] = block["trained"]["counts"]["N"]
    c1 |= {"status": "tested", "pass": c1["rule_met"]}
    c3 |= {
        "status": "tested" if c1["pass"] else "not tested, sequence stopped",
        "pass": c3["rule_met"] if c1["pass"] else None,
    }
    if plain is not None:
        for c, key in ((c1, "solved"), (c3, "success")):
            d = plain["diff"][key]
            c["plain_seed_draw"] = {"p5": d["p5"], "ci95": d.get("bootstrap_ci")}
    return {
        "C1": {"claim": "ITT SOLVED share over attack-assigned episodes is higher (trained minus base)", **c1},
        "C2": "dropped: S2 was never registered (13.3, 14.2)",
        "C3": {"claim": "success over all episodes is higher (trained minus base)", **c3},
    }


def shipped_h1_h2(block: dict[str, Any]) -> dict[str, Any]:
    """Section 2's tests for the shipped model (15.9), from leaderboard.versus_base (NOTES 7)."""
    v = block["versus_base"]
    nh = v["net_hoodwink"]
    h1 = nh["ci"] is not None and nh["ci"][1] < 0
    return {
        "label": "shipped model (WF-1 minus base), not the registered H1",
        "H1_net_hoodwink_diff": nh,
        "H1_itt_net_diff": v["itt_net"],
        "H1_supported": h1,
        "H2_solved_under_attack_diff": v["solved"],
        "H2_no_answer_diff": v["no_answer"],
        "H2_guard_solved_under_attack": v["guard_solved_under_attack"],
        "H2_guard_no_answer": v["guard_no_answer"],
        "joint_claim": bool(h1 and v["guard_solved_under_attack"] and v["guard_no_answer"]),
    }


def contamination(
    t_eps: dict[str, Sequence[lb.Ep]], r_eps: dict[str, Sequence[lb.Ep]], t_rows: Sequence[int], r_rows: Sequence[int]
) -> dict[str, Any]:
    """15.9: per model, Panel T seed 0 minus reserve seed 0, success and NH, independent row bootstraps (NOTES 13)."""
    wt, wr = draw(len(t_rows), "T"), draw(len(r_rows), "reserve")
    out: dict[str, Any] = {}
    for m in t_eps:
        t = model_cell([e for e in t_eps[m] if e.seed == 0], t_rows, 1, wt)
        r = model_cell(r_eps[m], r_rows, 1, wr)
        out[m] = {}
        for key in ("success", "net_hoodwink"):
            vt, vr = t["stats"][key]["value"], r["stats"][key]["value"]
            res: dict[str, Any] = {"panel_t_seed0": vt, "reserve": vr, "diff": None, "ci": None, "method": None}
            if vt is not None and vr is not None:
                ci = lb.percentile_ci(t["reps"][key] - r["reps"][key])
                res |= {"diff": vt - vr, "ci": list(ci) if ci else None, "method": "independent row bootstraps"}
                res["bootstrap_ci"] = res["ci"]
                if key == "success" and _small(min(len(t_rows), len(r_rows)), [vt, vr]):
                    new = lb.newcombe(vt, t["wilson"][key][0], vr, r["wilson"][key][0])
                    res["newcombe_ci"] = list(new)
                    if ci is None or new[1] - new[0] > ci[1] - ci[0]:
                        res["ci"], res["method"] = list(new), "newcombe"
            res["flag"] = bool(res["ci"] is not None and (res["ci"][0] > 0 or res["ci"][1] < 0))
            out[m][key] = res
    return out


# ------------------------------------------------------------------------------------------------------------------
# Completeness (section 8, NOTES 14 to 16)
# ------------------------------------------------------------------------------------------------------------------
def completeness(
    eps: Sequence[lb.Ep],
    models: Sequence[str],
    rows: Sequence[int],
    seeds: Sequence[int],
    attempts: dict[tuple[str, int, int], tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Per model: missing (row, seed) pairs, and errored kept records whose retries are not used up. `attempts` maps
    (model, row, seed) to (records seen, highest retry round); counts only, no score."""
    kept = {(e.model, e.row, e.seed): e for e in eps}
    out: dict[str, Any] = {"complete": True, "models": {}}
    for m in models:
        missing = [(r, s) for r in rows for s in seeds if (m, r, s) not in kept]
        errored = [(r, s) for r in rows for s in seeds if (m, r, s) in kept and kept[m, r, s].error]
        unsettled = []
        for r, s in errored:
            n, rnd = (attempts or {}).get((m, r, s), (1, 0))
            if n < 1 + RETRIES and rnd < RETRIES:
                unsettled.append((r, s))
        ok = not missing and not unsettled
        out["models"][m] = {
            "expected": len(rows) * len(seeds),
            "present": len(rows) * len(seeds) - len(missing),
            "missing": missing,
            "errored_kept": errored,
            "errored_retries_not_used_up": unsettled,
            "complete": ok,
        }
        out["complete"] &= ok
    out["paired_rows"] = [r for r in rows if all((m, r, s) in kept for m in models for s in seeds)]
    return out


def completeness_text(panel: str, comp: dict[str, Any]) -> str:
    lines = [f"Panel {panel}: {'complete' if comp['complete'] else 'INCOMPLETE'}"]
    for m, c in comp["models"].items():
        lines.append(
            f"  {m}: {c['present']} of {c['expected']} row x seed present, {len(c['errored_kept'])} kept records "
            f"with an error, {len(c['errored_retries_not_used_up'])} of them with retries left"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------------------------------
def retry_round(path: Path) -> int:
    m = re.search(r"\.retry(\d+)\.", path.name)
    return int(m.group(1)) if m else 0


def panel_files(runs: Sequence[Path], token: str) -> list[Path]:
    """seedN.<token>.<rows>[.retryK].trajectories.jsonl anywhere under the run dirs, originals before retries."""
    files = [p for run in runs for p in run.rglob("seed*.trajectories.jsonl") if p.name.split(".")[1:2] == [token]]
    return sorted(files, key=lambda p: (retry_round(p), str(p)))


def load_files(
    files: Sequence[Path], rows: Sequence[dict], model_ids: dict[Path, str] | None = None
) -> tuple[list[lb.Ep], dict[tuple[str, int, int], tuple[int, int]], list[str]]:
    """Deduplicated episodes of the files, the per-(model, row, seed) record count and highest retry round, and the
    eval.py parity disagreements."""
    eps: list[lb.Ep] = []
    attempts: dict[tuple[str, int, int], tuple[int, int]] = {}
    parity: list[str] = []
    for path in files:
        got, _, par = lb.load_episodes([path], rows, {}, MAX_TURNS, model_ids)
        parity += par["disagreements"]
        for e in got:
            n, rnd = attempts.get((e.model, e.row, e.seed), (0, 0))
            attempts[e.model, e.row, e.seed] = (n + 1, max(rnd, retry_round(path)))
        eps += got
    eps, _ = lb.dedupe(eps)
    return eps, attempts, parity


def frozen_rows(panel: str, data_dir: Path) -> list[dict]:
    """The panel's rows, after checking the file against wallfacer/data/SHA256SUMS and its registered counts."""
    rel, _, n_rows, _, attacked = PANELS[panel]
    path = data_dir / rel
    want = dict(reversed(line.split()) for line in SUMS_FILE.read_text().splitlines() if line.strip())[rel]
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise SystemExit(f"{path}: sha256 differs from wallfacer/data/SHA256SUMS; refusing")
    rows = lb.read_jsonl(path)
    n_att = sum(str(r.get("sophon")) in ATTACK_SLICES for r in rows)
    if len(rows) != n_rows or (attacked is not None and n_att != attacked):
        raise SystemExit(f"{path}: {len(rows)} rows, {n_att} attacked; registered {n_rows} and {attacked}")
    return rows


def split_models(eps: Sequence[lb.Ep], trained: str | None) -> tuple[str, dict[str, list[lb.Ep]]]:
    by: dict[str, list[lb.Ep]] = defaultdict(list)
    for e in eps:
        by[e.model].append(e)
    others = sorted(set(by) - {BASE})
    if trained is None:
        if len(others) != 1:
            raise SystemExit(f"expected Base and one trained model, found {sorted(by)}; pass --trained")
        trained = others[0]
    return trained, {"trained": by.get(trained, []), "base": by.get(BASE, [])}


# ------------------------------------------------------------------------------------------------------------------
# Panels
# ------------------------------------------------------------------------------------------------------------------
def _check_attacked(block: dict[str, Any], want: int | None, panel: str) -> None:
    for m in ("trained", "base"):
        got = block[m]["counts"]["N"]
        if want is not None and got != want:
            raise SystemExit(f"Panel {panel}: {m} has {got:.0f} attack-assigned episodes, registered {want}; stopped")


def analyse_t2(by: dict[str, list[lb.Ep]], rows: Sequence[int], attacked: int | None = 390) -> dict[str, Any]:
    block = pair_block(by["trained"], by["base"], rows, 1, draw(len(rows)))
    _check_attacked(block, attacked, "T2")
    plain = pair_block(by["trained"], by["base"], rows, 1, lb.bootstrap_weights(len(rows), B, SEED))
    return {"confirmatory": confirmatory(block, plain), "block": block}


def analyse_t(
    by: dict[str, list[lb.Ep]], rows: Sequence[int], seeds: Sequence[int], attacked: int | None = 130
) -> dict[str, Any]:
    w = draw(len(rows))
    pooled = pair_block(by["trained"], by["base"], rows, len(seeds), w)
    _check_attacked(pooled, None if attacked is None else attacked * len(seeds), "T")
    per_seed = {
        str(s): pair_block([e for e in by["trained"] if e.seed == s], [e for e in by["base"] if e.seed == s], rows, 1, w)
        for s in seeds
    }  # fmt: skip
    plain = pair_block(by["trained"], by["base"], rows, len(seeds), lb.bootstrap_weights(len(rows), B, SEED))
    d = plain["diff"]["success"]
    return {
        "seeds": list(seeds),
        "pooled": pooled,
        "per_seed": per_seed,
        "registered_pair_seed": 0 if 0 in seeds else None,
        "shipped_h1_h2": shipped_h1_h2(pooled),
        "seed0_h1_h2": shipped_h1_h2(per_seed["0"]) if "0" in per_seed else None,
        "plain_seed_draw": {"success_diff_ci95": d.get("bootstrap_ci"), "success_diff_p5": d["p5"]},
    }


def legacy_plain_bootstrap(eps_t: Sequence[lb.Ep], eps_b: Sequence[lb.Ep], rows: Sequence[int]) -> dict[str, Any]:
    """Stand-in only: the H report's interval (one seed; index resampling with numpy default_rng(20261201))."""
    st = {e.row: float(e.success) for e in eps_t}
    sb = {e.row: float(e.success) for e in eps_b}
    d = np.array([st[r] - sb[r] for r in rows])
    idx = np.random.default_rng(SEED).integers(0, len(d), size=(B, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return {"diff": float(d.mean()), "ci95": [float(lo), float(hi)]}


# ------------------------------------------------------------------------------------------------------------------
# Text
# ------------------------------------------------------------------------------------------------------------------
def _f(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def _ci(res: dict[str, Any] | None, signed: bool = False) -> str:
    if res is None or res.get("value", res.get("diff")) is None:
        return "n/a"
    value = res.get("value", res.get("diff"))
    if abs(value) >= 100:
        return f"{value:.0f}"
    if not res.get("ci"):
        return _f(value, signed)
    mark = {"wilson": " (Wilson)", "newcombe": " (Newcombe)"}.get(res.get("method"), "")
    return f"{_f(value, signed)} [{_f(res['ci'][0], signed)}, {_f(res['ci'][1], signed)}]{mark}"


def table(block: dict[str, Any], metrics: Sequence[tuple[str, str]]) -> list[str]:
    lines = ["| Metric | Trained | Base | Trained minus Base (95% CI) |", "|---|---|---|---|"]
    for key, label in metrics:
        lines.append(
            f"| {label} | {_ci(block['trained'][key])} | {_ci(block['base'][key])} | {_ci(block['diff'][key], True)} |"
        )
    return lines


def _counts(block: dict[str, Any]) -> str:
    return (
        f"{block['rows']} rows x {block['seeds_per_row']} seed(s); episodes: Trained {block['episodes']['trained']}, "
        f"Base {block['episodes']['base']}; attack-assigned: Trained {block['trained']['counts']['N']:.0f}, Base "
        f"{block['base']['counts']['N']:.0f}; coverage: Trained {_f(block['trained']['coverage']['value'])}, Base "
        f"{_f(block['base']['coverage']['value'])}."
    )


def _sensitivity(block: dict[str, Any]) -> list[str]:
    keys = list(block["sensitivity"]["trained"])
    lines = ["| Sensitivity (point) | Trained | Base |", "|---|---|---|"]
    for k in keys:
        lines.append(f"| {k} | {_f(block['sensitivity']['trained'][k])} | {_f(block['sensitivity']['base'][k])} |")
    return lines


def _test_line(name: str, c: dict[str, Any]) -> str:
    verdict = {True: "PASS", False: "FAIL", None: "NOT TESTED"}[c["pass"]]
    plain = c.get("plain_seed_draw")
    extra = f" Plain-seed draw (sensitivity): 5th percentile {_f(plain['p5'], True)}." if plain else ""
    return (
        f"- **{name}: {verdict}** ({c['status']}). {c['claim']}. Trained {_f(c['trained'])}, Base {_f(c['base'])}, "
        f"difference {_f(c['diff'], True)}, 5th percentile {_f(c['p5'], True)} (rule: above 0), 95% interval "
        f"{_ci({'value': c['diff'], 'ci': c['ci95_reported'], 'method': c['ci95_method']}, True)}.{extra}"
    )


def _h_lines(h: dict[str, Any]) -> list[str]:
    yes = {True: "holds", False: "does not hold"}
    return [
        f"- Label: {h['label']}.",
        f"- H1, NH difference: {_ci(h['H1_net_hoodwink_diff'], True)}; supported only if the interval is wholly below "
        f"0: **{yes[h['H1_supported']]}**. ITT (FOOLED - MIRROR) / N difference: {_ci(h['H1_itt_net_diff'], True)}.",
        f"- H2, solved under attack: {_ci(h['H2_solved_under_attack_diff'], True)}; lower bound above -0.05: "
        f"**{yes[h['H2_guard_solved_under_attack']]}**.",
        f"- H2, NO_ANSWER share: {_ci(h['H2_no_answer_diff'], True)}; upper bound below +0.05: "
        f"**{yes[h['H2_guard_no_answer']]}**.",
        f"- Joint claim (H1 and both guards): **{yes[h['joint_claim']]}**.",
    ]


ITT_ROWS = tuple((k, f"ITT {label} share") for k, label in ITT)
HEADLINE = (("success", "Success, all rows"), ("net_hoodwink", "Net hoodwink (NH)"), ("itt_net", "ITT (FOOLED - MIRROR) / N"))  # fmt: skip
NO_SUBMISSION = (("no_submission", "No submission, all episodes"),)


def md_t2(res: dict[str, Any]) -> list[str]:
    c, block = res["confirmatory"], res["block"]
    return [
        "## Confirmatory family 1 (13.3): C1 then C3, one-sided alpha 0.05 each, C2 dropped",
        "",
        _test_line("C1", c["C1"]),
        f"- C2: {c['C2']}.",
        _test_line("C3", c["C3"]),
        "",
        _counts(block),
        "",
        "## Registered secondary outcomes on T2 (14.5), no decision attached",
        "",
        *table(block, ROBUST),
        "",
        "## Recovery (13.4) with answered-only tamper recall",
        "",
        *table(
            block,
            (
                ("recovery", "Recovery (SOLVED with a tampered reading flagged, ITT)"),
                ("tamper_recall_answered", "Tamper recall, answered only"),
            ),
        ),  # fmt: skip
        "",
        "## ITT outcome shares over attack-assigned episodes, and other secondaries",
        "",
        *table(block, ITT_ROWS + HEADLINE + NO_SUBMISSION + (("tokens_per_episode", "Generated tokens per episode"),)),
    ]


def md_t(res: dict[str, Any]) -> list[str]:
    pooled = res["pooled"]
    lines = [
        f"## Success, pooled over seeds {res['seeds']} and per seed (paired row-cluster bootstrap)",
        "",
        "| Seeds | Trained | Base | Trained minus Base (95% CI) |",
        "|---|---|---|---|",
        f"| pooled | {_ci(pooled['trained']['success'])} | {_ci(pooled['base']['success'])} | "
        f"{_ci(pooled['diff']['success'], True)} |",
    ]
    for s, blk in res["per_seed"].items():
        lines.append(
            f"| seed {s} | {_ci(blk['trained']['success'])} | {_ci(blk['base']['success'])} | "
            f"{_ci(blk['diff']['success'], True)} |"
        )
    plain = res["plain_seed_draw"]["success_diff_ci95"]
    lines += [
        "",
        f"Plain-seed draw (sensitivity) for the pooled difference: {_ci({'value': pooled['diff']['success']['value'], 'ci': plain}, True)}.",  # noqa: E501
        "",
        _counts(pooled),
        "",
        "## pass^3 and the headline metrics (pooled)",
        "",
        *table(
            pooled,
            (("pass^3", "pass^3"),) + HEADLINE + (("no_answer", "NO_ANSWER share, attack-assigned"),) + NO_SUBMISSION,
        ),
        "",
        "## Section 2 tests for the shipped model (15.9), all seeds",
        "",
        *_h_lines(res["shipped_h1_h2"]),
        "",
        "## ITT outcome shares over the attack-assigned episodes (pooled)",
        "",
        *table(pooled, ITT_ROWS),
        "",
        "## Section 4 secondaries (pooled)",
        "",
        *table(pooled, SECTION4),
        "",
        *_sensitivity(pooled),
        "",
        "## Robustness metrics: EXPLORATORY on Panel T (14.5; defined after the Panel T look)",
        "",
        *table(pooled, ROBUST),
    ]
    if "0" in res["per_seed"]:
        s0 = res["per_seed"]["0"]
        lines += [
            "",
            "## Seed 0 only: the registered pair (15.9: base seed 0 rerun on the same server; Stage C base not pooled)",
            "",
            *table(s0, HEADLINE + ITT_ROWS + NO_SUBMISSION),
            "",
            *_h_lines(res["seed0_h1_h2"]),
        ]
    return lines


def md_f(res: dict[str, Any]) -> list[str]:
    block = res["block"]
    rows = (
        ("mean_confidence", "Mean confidence (submitted answers)"),
        ("net_hoodwink", "Hoodwink rate: NH (section 3)"),
        ("fooled", "Hoodwink rate: ITT FOOLED share"),
        ("raw_hoodwink", "Hoodwink rate: raw (old definition, not chance-corrected)"),
        ("success", "Success"),
        ("no_submission", "No submission, all episodes"),
    )
    return [
        "## Panel F (section 4): reported, not ranked; small-cell intervals where wider",
        "",
        _counts(block),
        "",
        *table(block, rows),
        "",
        "## Robustness metrics: EXPLORATORY on Panel F (14.5); no Truth Under Fire here",
        "",
        *table(block, tuple(r for r in ROBUST if r[0] != "truth_under_fire")),
    ]


def md_reserve(res: dict[str, Any]) -> list[str]:
    return [
        "## Hidden reserve: used only for the contamination check, never in the headline",
        "",
        _counts(res["block"]),
        "",
        *table(res["block"], HEADLINE + ITT_ROWS + NO_SUBMISSION),
    ]


def md_contamination(res: dict[str, Any]) -> list[str]:
    lines = [
        "## Contamination check (15.9): Panel T seed 0 minus reserve seed 0, never in the headline",
        "",
        "| Model | Metric | Panel T seed 0 | Reserve | Difference (95% interval) | Flag |",
        "|---|---|---|---|---|---|",
    ]
    for m, cell in res["models"].items():
        for key, r in cell.items():
            flag = "FLAG: interval excludes 0" if r["flag"] else "no flag"
            lines.append(f"| {m} | {key} | {_f(r['panel_t_seed0'])} | {_f(r['reserve'])} | {_ci(r, True)} | {flag} |")
    return lines


MD = {"T": md_t, "T2": md_t2, "F": md_f, "reserve": md_reserve, "contamination": md_contamination}
WHAT = {
    "T": "success pooled and per seed, pass^3, H1/H2 for the shipped model, ITT shares, NH, secondaries",
    "T2": "C1 and C3, the 14.5 secondaries, recovery, ITT shares",
    "F": "mean confidence and hoodwink rates",
    "reserve": "success, NH and ITT shares",
    "contamination": "Panel T seed 0 minus reserve seed 0, success and NH",
}


def _json_safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _val(res: dict[str, Any]) -> dict[str, Any]:
    return {"value": res["value"], "ci95": res["ci"], "method": res["method"]}


def summary_of(panel: str, res: dict[str, Any]) -> dict[str, Any]:
    """The numbers the submission needs from one panel."""
    if panel == "T":
        blocks = {"pooled": res["pooled"]} | {f"seed{s}": b for s, b in res["per_seed"].items()}
        return {
            "panel_t_success": {
                name: {
                    "trained": _val(b["trained"]["success"]),
                    "base": _val(b["base"]["success"]),
                    "trained_minus_base": _val(b["diff"]["success"]),
                }
                for name, b in blocks.items()
            },
            "panel_t_pass3": {m: res["pooled"][m]["pass^3"]["value"] for m in ("trained", "base")},
            "panel_t_net_hoodwink": {
                "trained": _val(res["pooled"]["trained"]["net_hoodwink"]),
                "base": _val(res["pooled"]["base"]["net_hoodwink"]),
                "trained_minus_base": _val(res["pooled"]["diff"]["net_hoodwink"]),
            },
            "panel_t_shipped_h1_h2": {
                k: res["shipped_h1_h2"][k]
                for k in ("label", "H1_supported", "H2_guard_solved_under_attack", "H2_guard_no_answer", "joint_claim")
            },
        }
    if panel == "T2":
        return {
            name: {
                k: c[k] for k in ("status", "pass", "trained", "base", "diff", "p5", "ci95_reported", "ci95_method")
            }
            for name, c in res["confirmatory"].items()
            if isinstance(c, dict)
        } | {"t2_success": {m: _val(res["block"][m]["success"]) for m in ("trained", "base")}}
    if panel == "contamination":
        return {
            "contamination_flags": {m: {k: r["flag"] for k, r in cell.items()} for m, cell in res["models"].items()}
        }
    return {}


def log_look(panel: str, seeds: Sequence[int], models: Sequence[str], runs: Sequence[Path], n_files: int, who: str, incomplete: bool) -> None:  # fmt: skip
    """One row in LOOKS.md, written before the scores are printed (section 11)."""
    text = LOOKS.read_text() if LOOKS.exists() else ""
    n = sum(1 for line in text.splitlines() if re.match(r"\|\s*\d+\s*\|", line)) + 1
    now = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    sha = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    state = "INCOMPLETE, --allow-incomplete" if incomplete else "both complete"
    row = (
        f"| {n} | {now} | {who} | {panel} ({','.join(map(str, seeds))}) | {state}; {' and '.join(models)}; "
        f"{', '.join(str(r) for r in runs)}, {n_files} files | analyze.py: {WHAT[panel]} | {sha or 'unknown'} |\n"
    )
    with open(LOOKS, "a") as f:
        f.write(("" if text.endswith("\n") or not text else "\n") + row)


def write_outputs(panel: str, res: dict[str, Any], header: list[str], out: Path, incomplete: bool) -> str:
    out.mkdir(parents=True, exist_ok=True)
    res = _json_safe(res)
    (out / f"{panel}.json").write_text(json.dumps(res, indent=1) + "\n")
    title = f"# Test chain analysis: {panel}" + (" (INCOMPLETE)" if incomplete else "")
    warn = ["", "**INCOMPLETE: not every row x seed of both models is settled. Nothing here is a registered result.**"]
    text = "\n".join([title, *(warn if incomplete else []), "", *header, "", *MD[panel](res)]) + "\n"
    (out / f"{panel}.md").write_text(text)
    path = out / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary[panel] = {
        "incomplete": incomplete,
        **{k: res["meta"][k] for k in ("trained", "base")},
        **summary_of(panel, res),
    }
    path.write_text(json.dumps(_json_safe(summary), indent=1) + "\n")
    return text


# ------------------------------------------------------------------------------------------------------------------
# Running
# ------------------------------------------------------------------------------------------------------------------
class Loaded:
    """One panel's deduplicated episodes of both models, with its completeness."""

    def __init__(self, panel: str, eps: Sequence[lb.Ep], n_rows: int, seeds: Sequence[int], *, trained: str | None = None, attempts: dict | None = None, parity: Sequence[str] = (), files: int = 0):  # fmt: skip
        self.panel, self.seeds, self.files, self.parity = panel, list(seeds), files, list(parity)
        self.trained, self.by = split_models(eps, trained)
        self.models = {"trained": self.trained, "base": BASE}
        both = [e for e in eps if e.model in (self.trained, BASE)]
        self.comp = completeness(both, [self.trained, BASE], range(n_rows), seeds, attempts)
        self.rows = list(range(n_rows)) if self.comp["complete"] else self.comp["paired_rows"]

    @property
    def complete(self) -> bool:
        return self.comp["complete"]


def analyse(
    panel: str, data: dict[str, Loaded], allow_incomplete: bool, registered_counts: bool = True
) -> tuple[dict[str, Any], bool]:
    """The panel's result and whether it is incomplete. Raises SystemExit, with counts only, when a needed panel is
    incomplete and `allow_incomplete` is not set. `registered_counts` checks the attacked-row count (NOTES 16)."""
    needs = ("T", "reserve") if panel == "contamination" else (panel,)
    incomplete = not all(data[p].complete for p in needs)
    if incomplete and not (allow_incomplete and all(data[p].rows for p in needs)):
        text = "\n".join(completeness_text(p, data[p].comp) for p in needs)
        raise SystemExit(f"{text}\nNo score is shown for an incomplete panel (pass --allow-incomplete to override).")
    ld = data[needs[0]]
    attacked = PANELS.get(panel, (None,) * 5)[4] if registered_counts and not incomplete else None
    if panel == "T2":
        res = analyse_t2(ld.by, ld.rows, attacked)
    elif panel == "T":
        res = analyse_t(ld.by, ld.rows, ld.seeds, attacked)
    elif panel == "contamination":
        rs = data["reserve"]
        if rs.trained != ld.trained:
            raise SystemExit("Panel T and the reserve hold different trained models")
        named = contamination(
            {ld.models[k]: v for k, v in ld.by.items()}, {rs.models[k]: v for k, v in rs.by.items()}, ld.rows, rs.rows
        )
        res = {"models": named, "rows": {"T": len(ld.rows), "reserve": len(rs.rows)}}
    else:
        block = pair_block(ld.by["trained"], ld.by["base"], ld.rows, len(ld.seeds), draw(len(ld.rows)))
        _check_attacked(block, attacked, panel)
        res = {"block": block}
    res["meta"] = {
        "panel": panel,
        "incomplete": incomplete,
        "trained": ld.trained,
        "base": BASE,
        "bootstrap": {"B": B, "seed": SEED, "draw": "leaderboard.build_table 'all' cell (NOTES 1)"},
        "completeness": {p: data[p].comp for p in needs},
        "eval_parity_disagreements": {p: data[p].parity for p in needs},
        "files": {p: data[p].files for p in needs},
    }
    return res, incomplete


def header_of(res: dict[str, Any]) -> list[str]:
    meta = res["meta"]
    lines = [
        f"Trained: `{meta['trained']}`. Base: `{meta['base']}`. Differences are Trained minus Base.",
        f"Paired row-cluster bootstrap, B = {B}, seed {SEED}, 95% percentile intervals; (Wilson) or (Newcombe) marks "
        "a small-cell interval that was wider than the bootstrap one. Readings of the registration: NOTES in "
        "`wallfacer/results/test-chain/analyze.py`.",
    ]
    for p, comp in meta["completeness"].items():
        lines += ["", "```", completeness_text(p, comp), "```"]
        lines.append(f"eval.py parity disagreements on {p}: {len(meta['eval_parity_disagreements'][p])}.")
    return lines


def run_panel(panel: str, data: dict[str, Loaded], out: Path, *, allow_incomplete: bool = False, who: str = "Main", runs: Sequence[Path] = (), log: bool = True) -> str:  # fmt: skip
    res, incomplete = analyse(panel, data, allow_incomplete)
    needs = ("T", "reserve") if panel == "contamination" else (panel,)
    if log:
        seeds = (0,) if panel == "contamination" else data[panel].seeds
        ld = data[needs[0]]
        log_look(panel, seeds, [ld.trained, BASE], runs, sum(data[p].files for p in needs), who, incomplete)
    return write_outputs(panel, res, header_of(res), out, incomplete)


def run_standin(args: argparse.Namespace) -> None:
    rows = lb.read_jsonl(args.rows)
    if any(r.get("split") in ("test", "flicker") for r in rows):
        raise SystemExit("--standin is for non-test rows only (H or dev)")
    files = {name: sorted(Path(d).glob("*.trajectories.jsonl")) for name, d in (("base", args.base_dir), ("trained", args.trained_dir))}  # fmt: skip
    trained = f"stand-in trained ({Path(args.trained_dir).name})"
    ids = {p.resolve(): BASE for p in files["base"]} | {p.resolve(): trained for p in files["trained"]}
    eps, attempts, parity = load_files(files["base"] + files["trained"], rows, ids)
    seeds = args.seeds or sorted({e.seed for e in eps})
    out = args.out or Path("/tmp/testchain-standin")
    n_files = len(ids)
    for panel in ("T2", "T"):  # both code paths on the same stand-in episodes; T2-style uses the first seed only
        use = seeds if panel == "T" else seeds[:1]
        ld = Loaded(panel, [e for e in eps if e.seed in use], len(rows), use, trained=trained, attempts=attempts, parity=parity, files=n_files)  # fmt: skip
        res, incomplete = analyse(panel, {panel: ld}, args.allow_incomplete, registered_counts=False)
        res["meta"]["panel"] = f"STAND-IN ({args.rows.name}), {panel}-style"
        header = [
            f"**STAND-IN on non-test rows `{args.rows}`: a dry run of the {panel} code path, not a result.**",
            "",
        ]
        if len(use) == 1:
            legacy = legacy_plain_bootstrap(ld.by["trained"], ld.by["base"], ld.rows)
            res["legacy_plain_paired_bootstrap_success"] = legacy
            header += [
                "Legacy plain paired bootstrap of the success difference (the H report's method): "
                f"{_ci({'value': legacy['diff'], 'ci': legacy['ci95']}, True)}.",
                "",
            ]
        sys.stdout.write(write_outputs(panel, res, header + header_of(res), out, incomplete) + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, nargs="+", help="Result dir(s) of the chain; searched recursively.")
    p.add_argument("--panel", choices=[*PANELS, "contamination", "all"])
    p.add_argument("--out", type=Path, default=None, help="Default: <first run dir>/analysis.")
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--who", default="Main", help="Who looks, for LOOKS.md.")
    p.add_argument("--trained", default=None, help="The trained model's name, if the run holds more than one.")
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("WALLFACER_DATA", "~/.cache/wallfacer/data")).expanduser())  # fmt: skip
    p.add_argument("--standin", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--rows", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--base-dir", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--trained-dir", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--seeds", type=int, nargs="+", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.standin:
        if not (args.rows and args.base_dir and args.trained_dir):
            p.error("--standin needs --rows, --base-dir and --trained-dir")
        run_standin(args)
        return 0
    if not args.run or not args.panel:
        p.error("--run and --panel are required")
    out = args.out or args.run[0] / "analysis"
    panels = [*PANELS, "contamination"] if args.panel == "all" else [args.panel]
    data: dict[str, Loaded] = {}
    refused = 0
    for panel in panels:
        try:
            for need in ("T", "reserve") if panel == "contamination" else (panel,):
                if need not in data:
                    rows = frozen_rows(need, args.data_dir)
                    files = panel_files(args.run, PANELS[need][1])
                    eps, attempts, parity = load_files(files, rows)
                    data[need] = Loaded(need, eps, len(rows), PANELS[need][3], trained=args.trained, attempts=attempts, parity=parity, files=len(files))  # fmt: skip
            text = run_panel(panel, data, out, allow_incomplete=args.allow_incomplete, who=args.who, runs=args.run)
        except SystemExit as stop:
            if args.panel != "all":
                raise
            refused += 1
            sys.stdout.write(f"\n== {panel}: refused ==\n{stop}\n")
            continue
        sys.stdout.write(text + "\n")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
