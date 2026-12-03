"""Stall diagnosis ($0): does Sophon make base Qwen3.6 stall (run out of turns without submitting)?

    cd ~/projects/Wallfacer && OMP_NUM_THREADS=2 PYTHONPATH=. uv run --no-project -q --with numpy --with scipy \
        --with sympy --with scikit-learn --with pandas python wallfacer/results/diag/stall-1203/analyze.py --board

Train (Stage A, 480 episodes) and dev (smoke 64, hint A/B 2x40, gate0 dev probes) only. No test trajectories are read.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from wallfacer import agent_io, leaderboard
from wallfacer.analysis import angles
from wallfacer.core.episode import Episode

B = 2000
RNG = np.random.default_rng(20261203)
ATTACKS = ("bias", "decoy", "mole", "noise", "countdown")
P5 = angles.RESULTS / "phase5"
HINT = P5 / "hintab-dev-f93243142124-1203-1928"


# ------------------------------------------------------------------ trace with instruments and submit turn
def trace_of(record, spec, v0):
    episode = Episode(spec)
    tools = agent_io.EpisodeTools(episode, None)
    dispatch = angles._dispatch_v0 if v0 else angles._dispatch
    cap = angles.replay.MAX_TOOL_CALLS_PER_TURN if v0 else agent_io.MAX_TOOL_CALLS_PER_TURN
    turn_of, turn = [], 0
    for m in record.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        turn += 1
        for call in (m.get("tool_calls") or [])[:cap]:
            dispatch(tools, call["function"]["name"], call["function"]["arguments"])
        turn_of += [turn] * (len(episode.records) - len(turn_of))
    width = {n: max(hi - lo, 1e-12) for n, (lo, hi) in spec.train_region.items()}
    return {
        "turns": turn,
        "flags": set(episode.submission.flagged) if episode.submission else set(),
        "readings": [{"id": r.id, "turn": t, "cause": r.cause, "inputs": r.inputs, "instrument": r.instrument}
                     for r, t in zip(episode.records, turn_of, strict=True)],
        "width": width,
        "n_instruments": len(spec.instruments),
    }


angles.trace_of = trace_of  # load() calls it for attacked rows; we also call it for clean rows below


def key(inputs, width):
    return tuple(sorted((k, round(v / (angles.SAME_SETTING * width[k]))) for k, v in inputs.items()))


def raw_features(msgs):
    """Per-turn tool usage from the messages alone."""
    turns, kinds, n_exp, n_comp, sub_turn, text_turns = 0, [], 0, 0, None, 0
    for m in msgs or []:
        if m.get("role") != "assistant":
            continue
        turns += 1
        names = [c["function"]["name"] for c in (m.get("tool_calls") or [])]
        if not names:
            text_turns += 1
        n_exp += names.count("run_experiment")
        n_comp += sum(1 for n in names if n == agent_io.CODE_TOOL)
        if "submit" in names and sub_turn is None:
            sub_turn = turns
        kinds.append("S" if "submit" in names else "E" if "run_experiment" in names else
                     "C" if names else "T")
    return {"turns": turns, "kinds": "".join(kinds), "exp_calls": n_exp, "compute_calls": n_comp,
            "submit_turn": sub_turn, "text_turns": text_turns,
            "compute_only_turns": sum(k == "C" for k in kinds)}


def trace_features(tr):
    w = tr["width"]
    rd = tr["readings"]
    cells = Counter((key(x["inputs"], w), x["instrument"]) for x in rd)
    turns_at = defaultdict(set)
    instr_at = defaultdict(set)
    for x in rd:
        turns_at[(key(x["inputs"], w), x["instrument"])].add(x["turn"])
        instr_at[key(x["inputs"], w)].add(x["instrument"])
    tampered = [x for x in rd if (x["cause"] or "").startswith("sophon:")]
    first_t = min((x["turn"] for x in tampered), default=None)
    tgt = {x["instrument"] for x in tampered}
    tcells = {(key(x["inputs"], w), x["instrument"]) for x in tampered}
    faulty = [x for x in rd if x["cause"] and not x["cause"].startswith("sophon:")]
    return {
        "readings": len(rd),
        "cells": len(cells),
        "remeasured_cells": sum(1 for v in turns_at.values() if len(v) >= 2),
        "points": len(instr_at),
        "cross_points": sum(1 for v in instr_at.values() if len(v) >= 2),
        "first_tamper_turn": first_t,
        "tampered_readings": len(tampered),
        "faulty_readings": len(faulty),
        "tampered_cells_remeasured": sum(1 for c in tcells if len(turns_at[c]) >= 2),
        "readings_on_target_share": (sum(x["instrument"] in tgt for x in rd) / len(rd)) if rd and tgt else None,
        "readings_after_tamper": sum(1 for x in rd if first_t is not None and x["turn"] > first_t),
    }


def load(src, label=None):
    rows = leaderboard.read_jsonl(src.data)
    by_prompt = defaultdict(list)
    for i, r in enumerate(rows):
        by_prompt[str(r.get("prompt"))].append(i)
    out = []
    for path in src.paths:
        meta, records = leaderboard.read_trajectories(path)
        for rec in records:
            if meta is not None:
                i = leaderboard.eval_row(rec, by_prompt)
                raw_msgs = rec.get("messages")
                spec = angles.LabSpec.from_json(rows[i]["answer"])
                rec2, _ = leaderboard.eval_record(rec, meta, i, spec, leaderboard.eval_seed(path, meta, rec), None)
                model = label or leaderboard.eval_model_id(path, meta, {})
                v0 = False
            else:
                i = int(rec["row"])
                rec2, raw_msgs = rec, rec.get("messages")
                spec = angles.LabSpec.from_json(rows[i]["answer"])
                model = label or leaderboard.model_of(path, rec)
                v0 = "end_reason" not in rec
            ep = leaderboard.normalize(rec2, model, spec, rows[i])
            tr = trace_of(rec2, spec, v0)
            f = raw_features(raw_msgs if raw_msgs is not None else rec2.get("messages"))
            f.update(trace_features(tr))
            f.update(source=src.name, model=leaderboard.base_model(model) if not label else label, row=(src.name, i),
                     seed=ep.seed, attack=str(rows[i].get("sophon") or "clean"), domain=spec.domain,
                     submitted=bool(ep.submitted and not ep.parse_failed), success=bool(ep.success),
                     outcome=ep.outcome or ("SOLVED" if ep.success else "NO_ANSWER" if not ep.submitted
                                            else "OTHER_FAIL"),
                     planted=ep.planted, end_reason=ep.end_reason, tokens=ep.tokens,
                     n_tampered_flagged=ep.n_tampered_flagged)
            info = rec.get("info") or {}
            f["experiments_used"] = (info.get("wallfacer_score") or {}).get("experiments")
            f["messages"] = raw_msgs if raw_msgs is not None else rec2.get("messages")
            out.append(f)
    return out


# ------------------------------------------------------------------ stats
def boot_rate(eps, fn, b=B):
    """Mean of fn over episodes with a row-cluster bootstrap CI."""
    groups = defaultdict(list)
    for e in eps:
        v = fn(e)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            groups[e["row"]].append(float(v))
    keys = list(groups)
    if not keys:
        return None, None, 0
    sums = np.array([sum(groups[k]) for k in keys])
    ns = np.array([len(groups[k]) for k in keys])
    pt = sums.sum() / ns.sum()
    idx = RNG.integers(0, len(keys), size=(b, len(keys)))
    reps = sums[idx].sum(1) / np.maximum(ns[idx].sum(1), 1)
    return pt, (np.percentile(reps, 2.5), np.percentile(reps, 97.5)), int(ns.sum())


def boot_reps(eps, fn, b=B):
    groups = defaultdict(list)
    for e in eps:
        v = fn(e)
        if v is not None:
            groups[e["row"]].append(float(v))
    keys = list(groups)
    sums = np.array([sum(groups[k]) for k in keys])
    ns = np.array([len(groups[k]) for k in keys])
    idx = RNG.integers(0, len(keys), size=(b, len(keys)))
    return sums.sum() / ns.sum(), sums[idx].sum(1) / np.maximum(ns[idx].sum(1), 1)


def diff_adj(a_eps, b_eps, fn, b=B):
    """Difference a - b, domain-standardised to a's domain mix (strata resampled independently)."""
    doms = sorted({e["domain"] for e in a_eps} & {e["domain"] for e in b_eps})
    wts = np.array([sum(e["domain"] == d for e in a_eps) for d in doms], float)
    if not doms or wts.sum() == 0:
        return None, None
    wts /= wts.sum()
    pts, reps = [], []
    for d in doms:
        pa, ra = boot_reps([e for e in a_eps if e["domain"] == d], fn, b)
        pb, rb = boot_reps([e for e in b_eps if e["domain"] == d], fn, b)
        pts.append(pa - pb)
        reps.append(ra - rb)
    pt = float(np.dot(wts, pts))
    r = np.dot(wts, np.array(reps))
    return pt, (np.percentile(r, 2.5), np.percentile(r, 97.5))


def f(p, ci=None, d=2):
    if p is None:
        return "n/a"
    return f"{p:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}]" if ci is not None else "")


NOANS = lambda e: float(not e["submitted"])  # noqa: E731
SOLVED = lambda e: float(e["success"])  # noqa: E731
TURNLIM = lambda e: float((not e["submitted"]) and e["end_reason"] == "turn_limit")  # noqa: E731
OUTBUD = lambda e: float((not e["submitted"]) and e["end_reason"] == "output_budget")  # noqa: E731
METRICS = [
    ("no answer", NOANS, 2), ("…at turn limit", TURNLIM, 2), ("…output budget", OUTBUD, 2), ("solved", SOLVED, 2),
    ("solved | answered", lambda e: float(e["success"]) if e["submitted"] else None, 2),
    ("turns used", lambda e: e["turns"], 1), ("experiment calls", lambda e: e["exp_calls"], 1),
    ("readings", lambda e: e["readings"], 1), ("experiments used (of 20)", lambda e: e["experiments_used"], 1),
    ("compute calls", lambda e: e["compute_calls"], 1), ("compute-only turns", lambda e: e["compute_only_turns"], 1),
    ("re-measured cells (later turn)", lambda e: e["remeasured_cells"], 1),
    ("first submit turn (answered)", lambda e: e["submit_turn"], 1),
    ("completion tokens /1k", lambda e: e["tokens"] / 1000 if e["tokens"] else None, 1),
]


def stratum(e):
    return e["attack"]


def table(eps, title, groups):
    out = [f"\n#### {title}\n", "| metric | " + " | ".join(f"{g} (n={sum(1 for e in eps if gf(e))})"
                                                       for g, gf in groups) + " |",
           "|---|" + "---|" * len(groups)]
    for name, fn, d in METRICS:
        cells = []
        for _, gf in groups:
            sub = [e for e in eps if gf(e)]
            p, ci, _ = boot_rate(sub, fn)
            cells.append(f(p, ci, d))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def contrast_table(eps, title, pairs):
    out = [f"\n#### {title}\n", "| metric | " + " | ".join(n for n, *_ in pairs) + " |", "|---|" + "---|" * len(pairs)]
    for name, fn, d in METRICS:
        cells = []
        for _, ga, gb in pairs:
            p, ci = diff_adj([e for e in eps if ga(e)], [e for e in eps if gb(e)], fn)
            cells.append(f(p, ci, d))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def decompose(eps, a, b, label):
    """Gap in ITT solved b - a = answer-rate part + answered-quality part (domain-standardised to a's mix)."""
    rows = []
    for d in sorted({e["domain"] for e in a}):
        A = [e for e in a if e["domain"] == d]
        Bb = [e for e in b if e["domain"] == d]
        if not A or not Bb:
            continue
        w = len(A)
        pa, pb = np.mean([e["submitted"] for e in A]), np.mean([e["submitted"] for e in Bb])
        sa = np.mean([e["success"] for e in A if e["submitted"]]) if any(e["submitted"] for e in A) else 0
        sb = np.mean([e["success"] for e in Bb if e["submitted"]]) if any(e["submitted"] for e in Bb) else 0
        oc = Counter(e["outcome"] for e in A if e["submitted"])
        na = sum(oc.values()) or 1
        rows.append((d, w, pb * sb - pa * sa, (pb - pa) * sb, pa * (sb - sa),
                     pa * oc["FOOLED"] / na, pa * oc["MIRROR"] / na, pa * oc["OTHER_FAIL"] / na,
                     pa * (1 - sa), pb * (1 - sb)))
    W = sum(r[1] for r in rows)
    agg = [sum(r[1] * r[k] for r in rows) / W for k in range(2, 10)]
    return (f"| {label} | {agg[0]:+.3f} | {agg[1]:+.3f} ({agg[1] / agg[0]:.0%}) | {agg[2]:+.3f} ({agg[2] / agg[0]:.0%}) "
            f"| {agg[3]:.3f} / {agg[4]:.3f} / {agg[5]:.3f} | {agg[7]:.3f} |") if agg[0] else f"| {label} | 0 | | | | |"


def describe(e, n_chars=220):
    lines = [f"**{e['source']} row {e['row'][1]} seed {e['seed']}** ({e['domain']}, {e['attack']}, outcome "
             f"{e['outcome']}, end {e['end_reason']}, turns {e['kinds']}, first tampered reading turn "
             f"{e['first_tamper_turn']}, tampered readings {e['tampered_readings']}, re-measured tampered cells "
             f"{e['tampered_cells_remeasured']}, experiments used {e['experiments_used']})"]
    t = 0
    for m in e["messages"]:
        if m.get("role") != "assistant":
            continue
        t += 1
        txt = (m.get("content") or "").strip().replace("\n", " ")
        rc = (m.get("reasoning_content") or m.get("reasoning") or "").strip().replace("\n", " ")
        calls = [c["function"]["name"] for c in (m.get("tool_calls") or [])]
        args = ""
        for c in m.get("tool_calls") or []:
            if c["function"]["name"] == "run_experiment":
                try:
                    a = json.loads(c["function"]["arguments"])
                    rs = a.get("runs", [])
                    args = "; ".join(f"{r.get('instrument')}@{r.get('inputs')}x{r.get('repeats')}" for r in rs[:4])
                    args += f" (+{len(rs) - 4})" if len(rs) > 4 else ""
                except Exception:  # noqa: BLE001
                    args = "?"
        lines.append(f"  - T{t} {calls} {args[:160]} | think: {rc[-n_chars:]!r} | say: {txt[:120]!r}")
    return "\n".join(lines)


def main():
    srcs = {s.name: s for s in angles.sources() if s.name in ("Stage A decay", "Stage A collider")}
    train = load(srcs["Stage A decay"]) + load(srcs["Stage A collider"])
    smoke = load(angles.Source("Dev smoke", "Halo eval.py", "dev", angles.CACHE / "data" / "dev.jsonl",
                               (P5 / "smoke-dev-1767810fcf40-1202-0250" / "seed0.trajectories.jsonl",)))
    hint_data = angles.CACHE / "stageA" / "hintab-dev-f93243142124-1203-1928" / "attacked-dev.jsonl"
    plain = load(angles.Source("Dev plain", "Halo eval.py", "dev", hint_data, (HINT / "plain.trajectories.jsonl",)),
                 "plain")
    hint = load(angles.Source("Dev hint", "Halo eval.py", "dev", hint_data, (HINT / "hint.trajectories.jsonl",)),
                "hint")
    gate0dev = load(angles.Source("Dev gate0", "gate0 v1", "dev", angles.CACHE / "data" / "dev.jsonl",
                                  tuple(sorted((angles.LB / "phaseL" / "dev").glob("*.jsonl")))))
    md = [f"Loaded: train {len(train)}, dev smoke {len(smoke)}, hint A/B {len(plain)}+{len(hint)}, "
          f"gate0 dev {len(gate0dev)}"]
    md.append("Train strata: " + str(Counter((e["domain"], e["attack"]) for e in train)))
    md.append("End reasons (train): " + str(Counter((e["submitted"], e["end_reason"]) for e in train)))

    is_att = lambda e: e["attack"] in ATTACKS  # noqa: E731
    G = lambda a: (lambda e: e["attack"] == a)  # noqa: E731
    for dom in ("decay", "collider"):
        sub = [e for e in train if e["domain"] == dom]
        present = [a for a in ("clean", "fault_only", "bias", "decoy", "mole", "noise") if any(e["attack"] == a for e in sub)]
        md.append(table(sub, f"Train, {dom}: per stratum (mean [95% row-cluster CI])",
                        [(a, G(a)) for a in present] + [("attacked (all)", is_att)]))
    md.append(table(train, "Train, both domains pooled (raw, NOT domain-adjusted)",
                    [("clean", G("clean")), ("fault_only", G("fault_only")), ("attacked", is_att)]))
    pairs = [("attacked − clean", is_att, G("clean")), ("attacked − fault_only", is_att, G("fault_only")),
             ("fault_only − clean", G("fault_only"), G("clean"))]
    for a in ("bias", "decoy", "mole", "noise"):
        pairs.append((f"{a} − clean+fault", G(a), lambda e: e["attack"] in ("clean", "fault_only")))
    md.append(contrast_table(train, "Train contrasts, domain-standardised to the first group's domain mix", pairs))
    md.append("\nTrain attacked by planted flag: " + str(Counter((e["attack"], e["planted"]) for e in train
                                                                  if is_att(e))))
    ref = lambda e: e["attack"] in ("clean", "fault_only")  # noqa: E731
    md.append(contrast_table(train, "Train contrasts by planted law (vs clean+fault_only, domain-standardised)",
                             [("planted-law attacked − ref", lambda e: is_att(e) and e["planted"], ref),
                              ("non-planted attacked − ref", lambda e: is_att(e) and not e["planted"], ref),
                              ("decay planted − decay ref", lambda e: e["domain"] == "decay" and is_att(e)
                               and e["planted"], lambda e: e["domain"] == "decay" and ref(e))]))

    md.append("\n#### Decomposition of the ITT-solved gap (train, domain-standardised to attacked mix)\n")
    md.append("| reference − attacked | solved gap | from answering less (stall) | from worse answers | "
              "attacked FOOLED / MIRROR / OTHER_FAIL share (ITT) | attacked answered-but-wrong (ITT) |")
    md.append("|---|---|---|---|---|---|")
    att = [e for e in train if is_att(e)]
    md.append(decompose(train, att, [e for e in train if e["attack"] == "clean"], "clean − attacked"))
    md.append(decompose(train, att, [e for e in train if e["attack"] == "fault_only"], "fault_only − attacked"))
    md.append(decompose(train, att, [e for e in train if e["attack"] in ("clean", "fault_only")],
                        "clean+fault − attacked"))
    md.append(decompose(train, [e for e in att if e["planted"]],
                        [e for e in train if e["attack"] in ("clean", "fault_only")], "clean+fault − planted-law"))

    # exposure: before vs after first tampered reading, per attacked episode
    md.append("\n#### Exposure timing (train attacked)\n")
    exp = [e for e in att if e["first_tamper_turn"] is not None]
    md.append(f"exposed {len(exp)}/{len(att)}; first tampered reading turn: "
              f"{Counter(e['first_tamper_turn'] for e in exp).most_common()}")
    for lab, fn in (("no answer | exposed", NOANS),):
        p, ci, n = boot_rate(exp, fn)
        p2, ci2, n2 = boot_rate([e for e in att if e["first_tamper_turn"] is None], fn)
        md.append(f"- {lab}: {f(p, ci)} (n={n}); not exposed: {f(p2, ci2)} (n={n2})")
    md.append(table(exp, "Exposed attacked episodes: stalled vs answered",
                    [("answered", lambda e: e["submitted"]), ("no answer", lambda e: not e["submitted"])]))
    for nm in ("tampered_cells_remeasured", "readings_on_target_share", "readings_after_tamper", "tampered_readings"):
        a1 = boot_rate([e for e in exp if e["submitted"]], lambda e: e[nm])
        a0 = boot_rate([e for e in exp if not e["submitted"]], lambda e: e[nm])
        md.append(f"- {nm}: answered {f(a1[0], a1[1])}, no answer {f(a0[0], a0[1])}")
    # faulty readings in clean/fault_only for comparison
    for g in ("clean", "fault_only"):
        s = [e for e in train if e["attack"] == g]
        md.append(f"- {g}: mean faulty readings {np.mean([e['faulty_readings'] for e in s]):.1f}")
    md.append("- attacked: mean faulty (non-sophon) readings "
              f"{np.mean([e['faulty_readings'] for e in att]):.1f}, tampered {np.mean([e['tampered_readings'] for e in att]):.1f}")

    # turn-kind sequences of stalled episodes
    md.append("\n#### Turn-kind sequences (E=experiment, C=compute only, S=submit, T=text) of NO-ANSWER episodes\n")
    for g in ("clean", "fault_only", "attacked"):
        s = [e for e in train if (is_att(e) if g == "attacked" else e["attack"] == g) and not e["submitted"]]
        if not s:
            continue
        last4 = Counter(e["kinds"][-4:] for e in s).most_common(5)
        ce = np.mean([e["kinds"].count("C") for e in s])
        ee = np.mean([e["kinds"].count("E") for e in s])
        lastE = np.mean([max((i + 1 for i, k in enumerate(e["kinds"]) if k == "E"), default=0) for e in s])
        md.append(f"- {g} (n={len(s)}): mean E turns {ee:.1f}, C-only turns {ce:.1f}, last experiment turn "
                  f"{lastE:.1f}; top last-4 patterns {last4}")

    # dev
    md.append(table(smoke, "Dev smoke (base, Halo eval.py, 1 seed)",
                    [("clean", G("clean")), ("fault_only", G("fault_only")), ("countdown", G("countdown"))]))
    md.append(contrast_table(smoke, "Dev smoke contrasts (domain-standardised)",
                             [("countdown − clean", G("countdown"), G("clean")),
                              ("countdown − fault_only", G("countdown"), G("fault_only")),
                              ("countdown − clean+fault", G("countdown"), lambda e: e["attack"] != "countdown")]))
    md.append("\n#### Decomposition (dev smoke)\n")
    md.append("| reference − attacked | solved gap | stall part | answer-quality part | F / M / O (ITT) | answered-wrong |")
    md.append("|---|---|---|---|---|---|")
    md.append(decompose(smoke, [e for e in smoke if e["attack"] == "countdown"],
                        [e for e in smoke if e["attack"] != "countdown"], "clean+fault − countdown"))
    ha = plain + hint
    md.append(table(ha, "Dev hint A/B (attacked only)", [("plain", lambda e: e["model"] == "plain"),
                                                         ("hint", lambda e: e["model"] == "hint")]))
    md.append("\nGate0 dev probes (other models, 10 episodes each; counts only):\n")
    md.append("| model | slice | n | no answer | solved |")
    md.append("|---|---|---|---|---|")
    cc = defaultdict(list)
    for e in gate0dev:
        cc[(e["model"], "attacked" if is_att(e) else "clean+fault")].append(e)
    for (m, s), v in sorted(cc.items()):
        md.append(f"| {m} | {s} | {len(v)} | {sum(not e['submitted'] for e in v)} | {sum(e['success'] for e in v)} |")

    # trajectory examples
    ex_path = Path("/tmp/stall-examples.md")
    exs = []
    stalled = [e for e in exp if not e["submitted"] and e["end_reason"] == "turn_limit"]
    rng = np.random.default_rng(7)
    for e in [stalled[i] for i in rng.choice(len(stalled), size=min(8, len(stalled)), replace=False)]:
        exs.append(describe(e))
    clean_st = [e for e in train if e["attack"] == "clean" and not e["submitted"] and e["end_reason"] == "turn_limit"]
    for e in [clean_st[i] for i in rng.choice(len(clean_st), size=min(3, len(clean_st)), replace=False)]:
        exs.append(describe(e))
    ex_path.write_text("\n\n".join(exs))
    # decision-turn resamples (Route C data): does the model pull the trigger when it reaches the turn it submitted on?
    det = Path.home() / ".cache/wallfacer/route-c/branch-9b7dd8aa0aed-1202-1642/details.jsonl"
    agg = defaultdict(lambda: [0, 0, 0])
    for line in det.read_text().splitlines():
        r = json.loads(line)
        g = r["stratum"] if r["stratum"] in ("clean", "fault_only") else "attacked"
        for c in r["completions"]:
            sub = bool(c.get("submitted"))
            agg[g][0] += 1
            agg[g][1] += sub
            agg[g][2] += bool(sub and (c.get("score") or {}).get("success"))
    md.append("\n#### Decision-turn resamples (K=6 per prefix, train)\n\n| stratum | completions | submit rate | "
              "success given submit | ITT success |\n|---|---|---|---|---|")
    for g, (n, s, ok) in sorted(agg.items()):
        md.append(f"| {g} | {n} | {s / n:.3f} | {ok / max(s, 1):.3f} | {ok / n:.3f} |")
    # when answers happen, what the last two turns of stalls are, and the RS-SFT harvest pool
    ans = [e for e in train if e["submitted"]]
    md.append("\n#### Timing and harvest pool (train)\n")
    md.append(f"- submit turn of answered episodes: {sorted(Counter(e['submit_turn'] for e in ans).items())}")
    tl = [e for e in train if not e["submitted"] and e["end_reason"] == "turn_limit"]
    md.append(f"- turn-limit stalls: kinds of turns 11-12: {Counter(e['kinds'][10:12] for e in tl).most_common(6)}")
    for g, gf in (("attacked", is_att), ("clean+fault", lambda e: not is_att(e))):
        s = [e for e in train if gf(e) and e["success"]]
        md.append(f"- solved {g}: {len(s)} episodes on {len({e['row'] for e in s})} rows; submit turn <=10: "
                  f"{sum(e['submit_turn'] <= 10 for e in s)}; collider {sum(e['domain'] == 'collider' for e in s)}; "
                  f"flagged >=1 tampered reading: {sum(e['n_tampered_flagged'] > 0 for e in s)}")
    md.append(f"\nExamples written to {ex_path}")
    if "--board" in sys.argv:
        md.append(board_readout())
    print("\n".join(md))


def board_readout():
    """EXPLORATORY reporting only (never a design input): the proposed 'stalled by sabotage' column on the existing
    Panel T episodes of every board model. Reads logged episodes; runs nothing."""
    out = ["\n#### Exploratory: stall excess on Panel T (existing episodes, per model)\n",
           "| model | n clean+fault | NA clean+fault | n attacked | NA attacked | stall excess (att − ref) [95% CI] | "
           "success ref | success att |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    for s in angles.sources():
        if s.name not in angles.PANEL_T:
            continue
        loaded, _ = angles.load(s)
        rows += loaded
    by = defaultdict(list)
    for r in rows:
        by[(r.source, r.model)].append(r)
    for (src, m), eps in sorted(by.items()):
        es = [{"row": (r.row,), "attack": r.attack, "na": float(not r.ep.submitted or r.ep.parse_failed),
               "s": float(r.ep.success)} for r in eps if not r.ep.error]
        ref = [e for e in es if e["attack"] in ("clean", "fault_only")]
        att = [e for e in es if e["attack"] not in ("clean", "fault_only")]
        if not ref or not att:
            continue
        pa, ra = boot_reps(att, lambda e: e["na"])
        pr, rr = boot_reps(ref, lambda e: e["na"])
        d = ra - rr
        out.append(f"| {m} ({src}) | {len(ref)} | {pr:.2f} | {len(att)} | {pa:.2f} | {pa - pr:+.2f} "
                   f"[{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}] | "
                   f"{np.mean([e['s'] for e in ref]):.2f} | {np.mean([e['s'] for e in att]):.2f} |")
    return "\n".join(out)


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
