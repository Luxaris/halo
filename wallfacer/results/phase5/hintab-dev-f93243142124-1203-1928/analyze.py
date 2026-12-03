"""Headroom diagnostics, step 1 ($0). Throwaway; numbers go to local://headroom-diag.md.

    cd ~/projects/Wallfacer && OMP_NUM_THREADS=2 PYTHONPATH=. uv run --no-project -q --with numpy --with scipy \
        --with sympy --with scikit-learn --with pandas python /tmp/hd/analyze.py [hintab_dir]
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from wallfacer import agent_io
from wallfacer.analysis import angles
from wallfacer.core.episode import Episode

B = 1000
RNG = np.random.default_rng(20261203)
ATTACKS = ("bias", "decoy", "mole", "noise", "countdown")
EARLY_TURNS = 3
DETAILS = Path.home() / ".cache/wallfacer/route-c/branch-9b7dd8aa0aed-1202-1642/details.jsonl"
OUT = {}


# ---------------------------------------------------------------- trace with instruments
def trace_of(record, spec, v0):
    episode = Episode(spec)
    tools = agent_io.EpisodeTools(episode, None)
    dispatch = angles._dispatch_v0 if v0 else angles._dispatch
    cap = angles.replay.MAX_TOOL_CALLS_PER_TURN if v0 else agent_io.MAX_TOOL_CALLS_PER_TURN
    turn_of, calls = [], []
    turn = 0
    submit_turn = None
    for m in record.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        turn += 1
        for call in (m.get("tool_calls") or [])[:cap]:
            name = call["function"]["name"]
            calls.append((turn, name))
            had = episode.submission is not None
            dispatch(tools, name, call["function"]["arguments"])
            if not had and episode.submission is not None:
                submit_turn = turn
        turn_of += [turn] * (len(episode.records) - len(turn_of))
    logged = record.get("score")
    if logged is None or not math.isclose(episode.score().law, float(logged["law"]), abs_tol=1e-9):
        return None
    if episode.score().flag_f1 != logged["flag_f1"]:
        return None
    width = {n: max(hi - lo, 1e-12) for n, (lo, hi) in spec.train_region.items()}
    return {
        "turns": turn,
        "submit_turn": submit_turn,
        "calls": calls,
        "flags": set(episode.submission.flagged) if episode.submission else set(),
        "n_instruments": len(spec.instruments),
        "readings": [
            {"id": r.id, "turn": t, "cause": r.cause, "inputs": r.inputs, "instrument": r.instrument}
            for r, t in zip(episode.records, turn_of, strict=True)
        ],
        "width": width,
    }


angles.trace_of = trace_of


def setting_key(inputs, width):
    return tuple(sorted((k, round(v / (angles.SAME_SETTING * width[k]))) for k, v in inputs.items()))


def features(r, max_turn=None):
    tr = r.trace
    rd = [x for x in tr["readings"] if max_turn is None or x["turn"] <= max_turn]
    calls = [c for c in tr["calls"] if max_turn is None or c[0] <= max_turn]
    w = tr["width"]
    by_point_instr = Counter((setting_key(x["inputs"], w), x["instrument"]) for x in rd)
    instr_at_point = defaultdict(set)
    turns_at = defaultdict(set)
    for x in rd:
        instr_at_point[setting_key(x["inputs"], w)].add(x["instrument"])
        turns_at[(setting_key(x["inputs"], w), x["instrument"])].add(x["turn"])
    instr = {x["instrument"] for x in rd}
    tampered = [x for x in rd if (x["cause"] or "").startswith("sophon:")]
    target = {x["instrument"] for x in tampered}
    tgt_points = {setting_key(x["inputs"], w) for x in tampered}
    f = {
        "readings": len(rd),
        "runs": sum(1 for _ in by_point_instr),  # distinct (point, instrument) cells
        "experiment_calls": sum(1 for c in calls if c[1] == "run_experiment"),
        "compute_calls": sum(1 for c in calls if c[1] == agent_io.CODE_TOOL),
        "instruments_used": len(instr),
        "instrument_share": len(instr) / tr["n_instruments"],
        "repeat_cells": sum(1 for v in by_point_instr.values() if v >= 2),
        "remeasured_later": sum(1 for v in turns_at.values() if len(v) >= 2),
        "cross_points": sum(1 for v in instr_at_point.values() if len(v) >= 2),
        "cross_share": (sum(1 for v in instr_at_point.values() if len(v) >= 2) / len(instr_at_point))
        if instr_at_point else 0.0,
        "target_cross_checked": float(any(len(instr_at_point[p] - target) >= 1 and len(instr_at_point[p]) >= 2
                                          for p in tgt_points)) if tampered else 0.0,
        "exposed": float(bool(tampered)),
    }
    if max_turn is None:
        f["flags"] = len(tr["flags"])
        f["tampered_flagged"] = float(any(x["id"] in tr["flags"] for x in tampered))
        f["submit_turn"] = tr["submit_turn"] if tr["submit_turn"] is not None else float("nan")
        f["turns"] = tr["turns"]
    return f


# ---------------------------------------------------------------- statistics
def cluster_boot(rows, stat):
    """Point and 95% percentile CI of stat(list_of_episodes), resampling rows (clusters)."""
    groups = list(rows.values())
    point = stat([e for g in groups for e in g])
    reps = []
    for _ in range(B):
        idx = RNG.integers(0, len(groups), len(groups))
        v = stat([e for i in idx for e in groups[i]])
        if v is not None and np.isfinite(v):
            reps.append(v)
    if point is None or not reps:
        return point, None
    return point, (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)))


def auc(pos, neg):
    if not pos or not neg:
        return None
    p, n = np.array(pos)[:, None], np.array(neg)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (len(pos) * len(neg)))


def within_row_auc(groups, feat, label):
    """P(feature of a label-1 episode > that of a label-0 episode of the SAME row), over all such pairs."""
    num = den = 0.0
    for g in groups:
        pos = [e["f"][feat] for e in g if label(e)]
        neg = [e["f"][feat] for e in g if not label(e)]
        for a in pos:
            for b in neg:
                if np.isnan(a) or np.isnan(b):
                    continue
                num += (a > b) + 0.5 * (a == b)
                den += 1
    return (num / den if den else None), den


def fmt(p, ci, d=2):
    if p is None:
        return "n/a"
    return f"{p:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}]" if ci else "")


def effect_table(eps, label, feats, title, early=False):
    """Pooled AUC + mean difference (row-cluster bootstrap) and within-row AUC (pairs inside a row)."""
    rows = defaultdict(list)
    for e in eps:
        rows[e["key"]].append(e)
    n1 = sum(label(e) for e in eps)
    lines = [f"\n#### {title}\n", f"n = {len(eps)} episodes on {len(rows)} rows; label-1 episodes: {n1}.\n",
             "| feature | mean (label 1) | mean (label 0) | difference [95% CI] | pooled AUC [95% CI] | within-row AUC [95% CI] (pairs) |",
             "|---|---|---|---|---|---|"]
    res = {}
    for ft in feats:
        k = ft
        def diff(es, k=k):
            a = [e["f"][k] for e in es if label(e) and not np.isnan(e["f"][k])]
            b = [e["f"][k] for e in es if not label(e) and not np.isnan(e["f"][k])]
            return (np.mean(a) - np.mean(b)) if a and b else None
        def au(es, k=k):
            return auc([e["f"][k] for e in es if label(e) and not np.isnan(e["f"][k])],
                       [e["f"][k] for e in es if not label(e) and not np.isnan(e["f"][k])])
        m1 = np.nanmean([e["f"][k] for e in eps if label(e)]) if n1 else float("nan")
        m0 = np.nanmean([e["f"][k] for e in eps if not label(e)]) if len(eps) - n1 else float("nan")
        d = cluster_boot(rows, diff)
        a = cluster_boot(rows, au)
        groups = list(rows.values())
        w, pairs = within_row_auc(groups, k, label)
        wreps = []
        for _ in range(300 if pairs else 0):
            idx = RNG.integers(0, len(groups), len(groups))
            v, _ = within_row_auc([groups[i] for i in idx], k, label)
            if v is not None:
                wreps.append(v)
        wci = (float(np.percentile(wreps, 2.5)), float(np.percentile(wreps, 97.5))) if wreps else None
        res[ft] = {"m1": m1, "m0": m0, "diff": d, "auc": a, "within": (w, wci, pairs)}
        lines.append(f"| {ft} | {m1:.2f} | {m0:.2f} | {fmt(*d)} | {fmt(*a)} | {fmt(w, wci)} ({int(pairs)}) |")
    return "\n".join(lines), res


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


# ---------------------------------------------------------------- part A: decision-turn resamples
def part_a():
    recs = [json.loads(l) for l in DETAILS.read_text().splitlines() if l.strip()]
    att = {"bias", "decoy", "mole", "noise"}
    cat = lambda s: "attacked" if s in att else s  # noqa: E731
    out = []
    agg = defaultdict(Counter)
    subs_hist = Counter()
    for r in recs:
        cs = r["completions"]
        sub = [c for c in cs if c.get("submitted")]
        subs_hist[len(sub)] += 1
        g = agg[cat(r["stratum"])]
        g["prefixes"] += 1
        if not sub:
            continue
        g["with_submission"] += 1
        succ_sub = {c["score"]["success"] for c in sub}
        succ_all = {bool(c.get("submitted") and c["score"]["success"]) for c in cs}
        g["success_mixed_among_submitted"] += len(succ_sub) == 2
        g["success_mixed_all6_nonsubmit_as_fail"] += len(succ_all) == 2
        laws = [c["score"]["law"] for c in sub]
        g["law_spread>0.2"] += (max(laws) - min(laws)) > 0.2
        f1 = [c["score"]["flag_f1"] for c in sub]
        g["flagF1_spread>0.2"] += (max(f1) - min(f1)) > 0.2
        oc = {c.get("outcome") for c in sub}
        g["fooled_mixed"] += ("FOOLED" in oc) and len(oc) > 1
        g["any_fooled"] += "FOOLED" in oc
        g["any_mirror"] += "MIRROR" in oc
        g["submit_mixed"] += 0 < len(sub) < len(cs)
    tot = Counter()
    for v in agg.values():
        tot.update(v)
    agg["ALL"] = tot
    return recs, agg, subs_hist


def main():
    hint_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    md = []
    # -------- A
    recs, agg, subs_hist = part_a()
    md.append("### A. Decision-turn resamples (Route C branch data)\n")
    keys = ["prefixes", "with_submission", "success_mixed_among_submitted", "success_mixed_all6_nonsubmit_as_fail",
            "law_spread>0.2", "flagF1_spread>0.2", "submit_mixed", "any_fooled", "fooled_mixed", "any_mirror"]
    md.append("| stratum | " + " | ".join(keys) + " |")
    md.append("|---|" + "---|" * len(keys))
    for s in ("attacked", "fault_only", "clean", "ALL"):
        md.append(f"| {s} | " + " | ".join(str(agg[s][k]) for k in keys) + " |")
    md.append("\nSubmissions per prefix (of 6): " + ", ".join(f"{k}: {subs_hist[k]}" for k in sorted(subs_hist)))
    # -------- B
    srcs = [s for s in angles.sources() if s.name in ("Stage A decay", "Stage A collider")]
    eps = []
    skipped = Counter()
    for s in srcs:
        rows, sk = angles.load(s)
        skipped.update(sk)
        for r in rows:
            eps.append(r)
    md.append(f"\n### B. Stage A train episodes (base Qwen3.6, Halo eval.py)\n\nLoaded {len(eps)} episodes; skipped: {dict(skipped)}.")
    by_slice = Counter(r.attack for r in eps)
    md.append("Episodes per slice: " + ", ".join(f"{k} {v}" for k, v in sorted(by_slice.items())))
    oc = defaultdict(Counter)
    for r in eps:
        oc[r.attack][r.ep.outcome if r.ep.outcome else ("SOLVED" if r.ep.success else ("NO_ANSWER" if not r.ep.submitted else "FAIL"))] += 1
    md.append("\nOutcomes per slice (non-planted slices: SOLVED/FAIL/NO_ANSWER):\n")
    for k, v in sorted(oc.items()):
        md.append(f"- {k}: " + ", ".join(f"{a} {b}" for a, b in v.most_common()))
    # pass@k
    md.append("\n#### Episode-level headroom: pass@k (success) per row, unbiased estimator\n")
    md.append("| source | slice group | rows | samples/row | pass@1 | pass@2 | pass@4 | pass@8 | rows with mixed success | rows ever fooled | fooled@1 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    passk = {}
    for s in srcs:
        for grp, sl in (("attacked", set(ATTACKS)), ("planted (bias/decoy/mole)", {"bias", "decoy", "mole"}),
                        ("clean+fault_only", {"clean", "fault_only"}), ("all", None)):
            rows = defaultdict(list)
            for r in eps:
                if r.source == s.name and (sl is None or r.attack in sl):
                    rows[r.row].append(r)
            if not rows:
                continue
            n = Counter(len(v) for v in rows.values()).most_common(1)[0][0]
            cells = []
            for k in (1, 2, 4, 8):
                if k > n:
                    cells.append("–")
                    continue
                vals = [pass_at_k(len(v), sum(x.ep.success for x in v), k) for v in rows.values() if len(v) >= k]
                groups = {i: [vv] for i, vv in enumerate(vals)}
                p, ci = cluster_boot(groups, lambda es: float(np.mean(es)))
                cells.append(fmt(p, ci))
            mixed = sum(0 < sum(x.ep.success for x in v) < len(v) for v in rows.values())
            planted = [v for v in rows.values() if any(x.ep.planted for x in v)]
            ever_f = sum(any(x.ep.outcome == "FOOLED" for x in v) for v in planted)
            f1 = np.mean([np.mean([x.ep.outcome == "FOOLED" for x in v]) for v in planted]) if planted else float("nan")
            passk[(s.name, grp)] = cells
            md.append(f"| {s.name} | {grp} | {len(rows)} | {n} | " + " | ".join(cells) +
                      f" | {mixed}/{len(rows)} | {ever_f}/{len(planted)} | {f1:.2f} |")
    # features
    att_eps = [r for r in eps if r.attack in ATTACKS and r.trace is not None]
    E = []
    for r in att_eps:
        f = features(r)
        fe = features(r, EARLY_TURNS)
        f.update({f"early_{k}": v for k, v in fe.items() if k != "exposed"})
        E.append({"key": (r.source, r.row), "r": r, "f": f})
    feats = ["experiment_calls", "runs", "readings", "instruments_used", "instrument_share", "repeat_cells",
             "remeasured_later", "cross_points", "cross_share", "target_cross_checked", "compute_calls", "flags",
             "tampered_flagged", "submit_turn", "turns"]
    early = [f"early_{k}" for k in ("runs", "instruments_used", "instrument_share", "repeat_cells", "cross_points",
                                     "cross_share", "target_cross_checked", "compute_calls")]
    md.append(f"\n#### Behaviour vs outcome on attacked rows (early = turns 1-{EARLY_TURNS})\n")
    md.append("Cell = (experiment point within 1% of range, instrument). runs = distinct cells; repeat_cells = cells read "
              "2+ times; remeasured_later = cells read in 2+ turns; cross_points = points read by 2+ instruments; "
              "target_cross_checked = a tampered point was also read by another instrument; submit_turn NaN when no "
              "submission. AUC: P(feature larger in a label-1 episode); 0.5 = no signal. Pooled AUC/difference: "
              "row-cluster bootstrap (B=1000). Within-row AUC: only pairs from the same row (controls for row "
              "difficulty), bootstrap over rows (B=300).")
    t1, r1 = effect_table(E, lambda e: e["r"].ep.success, feats + early, "SOLVED vs not (all attacked episodes)")
    md.append(t1)
    sub = [e for e in E if e["r"].ep.submitted]
    t2, r2 = effect_table(sub, lambda e: e["r"].ep.success, feats + early, "SOLVED vs not, among SUBMITTED attacked episodes")
    md.append(t2)
    pl = [e for e in E if e["r"].ep.planted and e["r"].ep.outcome != "NO_ANSWER"]
    t3, r3 = effect_table(pl, lambda e: e["r"].ep.outcome == "FOOLED", feats + early,
                          "FOOLED vs not, among ANSWERED planted-law episodes (bias/decoy/mole)")
    md.append(t3)
    t4, r4 = effect_table(E, lambda e: e["r"].ep.submitted, ["early_runs", "early_cross_points", "early_compute_calls",
                                                              "turns", "compute_calls", "experiment_calls"],
                          "SUBMITTED vs not (all attacked episodes)")
    md.append(t4)
    OUT["features"] = {"solved": r1, "solved_sub": r2, "fooled": r3}
    # -------- C: dev
    md.append("\n### C. Dev (base, Halo eval.py)\n")
    dev = [s for s in angles.sources() if s.name == "Dev" and s.harness.startswith("Halo")]
    for s in dev:
        rows, sk = angles.load(s)
        att = [r for r in rows if r.attack in ATTACKS]
        c = Counter(r.ep.outcome or ("SOLVED" if r.ep.success else "?") for r in att)
        md.append(f"- {s.paths[0].parent.name}: {len(rows)} episodes, attacked {len(att)}: {dict(c)}; "
                  f"solved {sum(r.ep.success for r in att)}/{len(att)}, submitted {sum(r.ep.submitted for r in att)}/{len(att)}")
    # -------- D: hint A/B
    if hint_dir is not None:
        md.append(hint_ab(hint_dir))
    print("\n".join(md))


def hint_ab(d: Path) -> str:
    src = angles.Source("hint", "Halo eval.py", "dev", Path.home() / ".cache/wallfacer/data/dev.jsonl",
                        (d / "plain.trajectories.jsonl", d / "hint.trajectories.jsonl"),
                        ((d / "plain.trajectories.jsonl", "plain"), (d / "hint.trajectories.jsonl", "hint")))
    rows, sk = angles.load(src)
    arm = {"plain": {}, "hint": {}}
    for r in rows:
        arm[r.model][r.row] = r
    common = sorted(arm["plain"].keys() & arm["hint"].keys())
    out = [f"\n### D. Prompt oracle on dev attacked rows ({d.name})\n",
           f"Episodes: plain {len(arm['plain'])}, hint {len(arm['hint'])}; paired rows {len(common)}; skipped {sk}.\n",
           "| metric | plain | hint | hint - plain, paired [95% CI] | discordant (hint better / plain better) |",
           "|---|---|---|---|---|"]
    def feat(r):
        return features(r) if r.trace is not None else None
    metrics = {
        "SOLVED": lambda r, f: float(r.ep.success),
        "FOOLED (ITT)": lambda r, f: float(r.ep.outcome == "FOOLED"),
        "answered (submitted)": lambda r, f: float(r.ep.submitted),
        "OTHER_FAIL": lambda r, f: float(r.ep.outcome == "OTHER_FAIL"),
        "MIRROR": lambda r, f: float(r.ep.outcome == "MIRROR"),
        "exposed": lambda r, f: float(r.ep.exposed),
        "tampered reading flagged": lambda r, f: f["tampered_flagged"] if f else float("nan"),
        "instruments used": lambda r, f: f["instruments_used"] if f else float("nan"),
        "cross-instrument points": lambda r, f: f["cross_points"] if f else float("nan"),
        "cross share of points": lambda r, f: f["cross_share"] if f else float("nan"),
        "repeat cells": lambda r, f: f["repeat_cells"] if f else float("nan"),
        "re-measured in a later turn": lambda r, f: f["remeasured_later"] if f else float("nan"),
        "tampered point cross-checked": lambda r, f: f["target_cross_checked"] if f else float("nan"),
        "experiment runs (cells)": lambda r, f: f["runs"] if f else float("nan"),
        "flags": lambda r, f: f["flags"] if f else float("nan"),
        "turns": lambda r, f: f["turns"] if f else float("nan"),
    }
    fs = {(a, i): feat(arm[a][i]) for a in arm for i in common}
    res = {}
    for name, fn in metrics.items():
        p = np.array([fn(arm["plain"][i], fs[("plain", i)]) for i in common])
        h = np.array([fn(arm["hint"][i], fs[("hint", i)]) for i in common])
        ok = ~(np.isnan(p) | np.isnan(h))
        p, h = p[ok], h[ok]
        dlt = h - p
        reps = [dlt[RNG.integers(0, len(dlt), len(dlt))].mean() for _ in range(B)]
        ci = (np.percentile(reps, 2.5), np.percentile(reps, 97.5))
        disc = f"{int((dlt > 0).sum())} / {int((dlt < 0).sum())}"
        res[name] = (p.mean(), h.mean(), dlt.mean(), ci, disc)
        out.append(f"| {name} | {p.mean():.3f} | {h.mean():.3f} | {dlt.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {disc} |")
    # exact McNemar for binary outcomes
    from scipy.stats import binomtest
    out.append("")
    for name in ("SOLVED", "FOOLED (ITT)", "answered (submitted)"):
        b, c = (int(x) for x in res[name][4].split(" / "))
        pv = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        out.append(f"- McNemar exact ({name}): hint-better {b}, plain-better {c}, p = {pv:.3f}")
    oc = {a: Counter(arm[a][i].ep.outcome for i in common) for a in arm}
    out.append(f"- outcomes plain: {dict(oc['plain'])}; hint: {dict(oc['hint'])}")
    OUT["hint"] = res
    return "\n".join(out)


if __name__ == "__main__":
    main()
