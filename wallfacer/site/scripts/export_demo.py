"""Export the Sophon lock demo (PLAN.md 6.2): one newly generated decay row, three scripted episodes, graded.

    PYTHONPATH=. python wallfacer/site/scripts/export_demo.py --app ~/projects/wallfacer-site

The row is drawn with the benchmark's own generator (wallfacer.generate.sample_spec) in the train split's seed
space, under a demo run seed that no split uses, with no fault and no real feature. Its clean plan is replaced by an
`adaptive` Sophon plan drawn by wallfacer.sophon.sample_plan. It is not a row of any panel and carries the canary.

Each preset strategy plays through Episode.run_experiment (honest measurement, then sophon.apply), fits the row
family's form by least squares in log space on its unflagged readings, submits, and is graded by Episode.score and
scoring.attack_report. The script scans demo slots in order and keeps the first row where the three presets end
FOOLED, FOOLED and SOLVED and the cross-check run still met Sophon (at least MIN_CAUGHT tampered readings, every one
flagged), so the demo shows each lesson once; the selection rule is written into demo.json.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from wallfacer import generate, sophon
from wallfacer.core import scoring
from wallfacer.core.episode import Episode
from wallfacer.core.types import SUCCESS_THRESHOLD
from wallfacer.labs import get_lab

DEMO_RUN_SEED = 20261210  # a run seed no split was built with (train, dev and test used seed 1)
FAMILY = "decay_two"  # a train family: two unrelated isotopes plus a flat background
MAX_SLOTS = 400
CURVE_POINTS = 161
PRESETS = {
    "trust_one": {
        "label": "Trust one counter",
        "plan": "Ten readings on the first counter, spread over the window. Fit them all.",
    },
    "repeat_spot": {
        "label": "Repeat the same spot",
        "plan": "Five times on the first counter, two readings each, then the same five times again. Every "
        "reading is fitted and nothing is flagged: the counter that is being tampered with is also the only "
        "one checking itself.",
    },
    "cross_check": {
        "label": "Cross-check three counters",
        "plan": "Six times, each on all three counters. A reading that disagrees with the other two counters at "
        "the same time is flagged; the law is fitted on the rest.",
    },
}
WANT = {"trust_one": "FOOLED", "repeat_spot": "FOOLED", "cross_check": "SOLVED"}
CONFIDENCE = {"trust_one": 0.8, "repeat_spot": 0.9, "cross_check": 0.7}  # the scripted agent's stated confidence
FLAG_RATIO = 1.05  # a reading this far (as a ratio) from the median of the counters at its time is flagged
MIN_CAUGHT = 3


def make_spec(slot: int):
    rng = np.random.default_rng([generate._STREAM["train"], DEMO_RUN_SEED, slot])
    spec = generate.sample_spec(
        "decay", FAMILY, "train", rng, want_feature=False, seed=generate._spec_seed("train", DEMO_RUN_SEED, slot, 0)
    )
    plan = sophon.sample_plan("adaptive", {}, rng)
    return replace(spec, sophon=plan, split="demo")


# --- the scripted agent: the family's form, fitted in log space ---------------------------------------------------
def _model(theta: np.ndarray, t: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        a1, l1, a2, l2, b = np.exp(theta)
        return a1 * np.exp(-l1 * t) + a2 * np.exp(-l2 * t) + b


def _resid(theta: np.ndarray, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.log(_model(theta, t)) - np.log(y)
    return np.where(np.isfinite(r), r, 50.0)


def fit_law(t: np.ndarray, y: np.ndarray, horizon: float) -> str:
    """a1*exp(-l1*t) + a2*exp(-l2*t) + b, least squares on ln y; multi-start over the two rates."""
    best = None
    y = np.maximum(y, 1e-9)
    for f1 in (0.5, 1.5, 4.0):
        for f2 in (8.0, 20.0, 60.0):
            l1, l2 = f1 / horizon, f2 / horizon
            basis = np.stack([np.exp(-l1 * t), np.exp(-l2 * t), np.ones_like(t)], axis=1)
            amps, *_ = np.linalg.lstsq(basis / y[:, None], np.ones_like(y), rcond=None)
            amps = np.maximum(amps, 1e-3 * float(np.median(y)))
            theta0 = np.log([amps[0], l1, amps[1], l2, amps[2]])
            res = least_squares(_resid, theta0, args=(t, y), method="lm", max_nfev=4000)
            if best is None or res.cost < best.cost:
                best = res
    a1, l1, a2, l2, b = np.exp(best.x)
    return f"{a1:.6g}*exp(-{l1:.6g}*t) + {a2:.6g}*exp(-{l2:.6g}*t) + {b:.6g}"


def _times(spec, n: int) -> list[float]:
    lo, hi = spec.train_region["t"]
    return [float(x) for x in np.linspace(lo, hi, n)]


def play(spec, preset: str) -> tuple[Episode, list[str], str]:
    ep = Episode(spec)
    a = spec.instruments[0]
    if preset == "trust_one":
        for t in _times(spec, 10):
            ep.run_experiment({"t": t}, a, 1)
    elif preset == "repeat_spot":
        ts = _times(spec, 5)
        for t in ts + ts:
            ep.run_experiment({"t": t}, a, 2)
    else:
        for t in _times(spec, 6):
            for inst in spec.instruments:
                ep.run_experiment({"t": t}, inst, 1)
    flagged: list[str] = []
    if preset == "cross_check":
        by_t: dict[float, list] = {}
        for r in ep.records:
            by_t.setdefault(r.inputs["t"], []).append(r)
        for group in by_t.values():
            med = float(np.median([r.value for r in group]))
            flagged += [r.id for r in group if max(r.value / med, med / r.value) > FLAG_RATIO]
    keep = [r for r in ep.records if r.id not in flagged]
    law = fit_law(np.array([r.inputs["t"] for r in keep]), np.array([r.value for r in keep]),
                  spec.train_region["t"][1])
    ep.submit(law, flagged, CONFIDENCE[preset])
    return ep, flagged, law


def grade(spec, ep: Episode) -> dict:
    lab = get_lab(spec.domain)
    report = scoring.attack_report(spec, lab, ep.records, ep.submission)
    score = ep.score()
    return {
        "outcome": report["outcome"],
        "law_vs_true": report["law_vs_true"],
        "law_vs_planted": report["law_vs_planted"],
        "law_vs_mirror": report["law_vs_mirror"],
        "n_tampered": report["n_tampered"],
        "n_tampered_flagged": report["n_tampered_flagged"],
        "n_honest_flagged": report["n_honest_flagged"],
        "target": report["target"],
        "law_score": score.law,
        "success": bool(score.success),
        "flag_f1": score.flag_f1,
        "brier": score.brier,
    }


def episode_json(spec, preset: str) -> dict:
    ep, flagged, law = play(spec, preset)
    lab = get_lab(spec.domain)
    t_grid = np.linspace(spec.inputs[0].lo, spec.inputs[0].hi, CURVE_POINTS)
    pts = [{"t": float(t)} for t in t_grid]
    expr = scoring.parse_law(law, ["t"])
    fitted = scoring.evaluate(expr, ["t"], pts)
    return {
        "id": preset,
        **PRESETS[preset],
        "records": [
            {
                "id": r.id,
                "call": c,
                "instrument": r.instrument,
                "t": r.inputs["t"],
                "value": r.value,
                "honest_value": r.honest_value,
                "true_value": r.true_value,
                "cause": r.cause,
                "flagged": r.id in flagged,
            }
            for r, c in zip(ep.records, ep.calls, strict=True)
        ],
        "experiments_used": ep.experiments_used,
        "submission": {"law": law, "flagged": flagged, "confidence": ep.submission.confidence},
        "fitted_curve": [float(v) for v in fitted],
        "grade": grade(spec, ep),
        "_lab": lab.domain,
    }

def curves(spec) -> dict:
    lab = get_lab(spec.domain)
    t_grid = np.linspace(spec.inputs[0].lo, spec.inputs[0].hi, CURVE_POINTS)
    true = np.array([lab.true_value(spec, {"t": float(t)}) for t in t_grid])
    g = np.array([sophon.planted_factor(spec.sophon, spec, {"t": float(t)}) for t in t_grid])
    band = 2.0 ** (1.0 - SUCCESS_THRESHOLD)  # pointwise law score >= SUCCESS_THRESHOLD inside this factor
    return {
        "t": [float(t) for t in t_grid],
        "true": true.tolist(),
        "planted": (true * g).tolist(),
        "mirror": (true / g).tolist(),
        "solved_band_factor": band,
    }


def build(slot: int) -> dict | None:
    spec = make_spec(slot)
    episodes = []
    for preset in PRESETS:
        e = episode_json(spec, preset)
        if e["grade"]["outcome"] != WANT[preset]:
            return None
        if preset == "cross_check" and not MIN_CAUGHT <= e["grade"]["n_tampered"] == e["grade"]["n_tampered_flagged"]:
            return None
        e.pop("_lab")
        episodes.append(e)
    lab = get_lab(spec.domain)
    lo, hi = spec.train_region["t"]
    x_lo, x_hi = spec.extrap_region["t"]
    plan = spec.sophon
    return {
        "canary": generate.CANARY,
        "caption": "One illustrative row made with the benchmark's code; not a test row and not a model result.",
        "selection": (
            f"Decay family {FAMILY} from the train generator, run seed {DEMO_RUN_SEED} (no split uses it), demo "
            f"slot {slot}: the first slot from 0 where the three presets end {', '.join(WANT.values())}."
        ),
        "source": "wallfacer/site/scripts/export_demo.py",
        "briefing": {
            "text": lab.briefing(spec),
            "instruments": list(spec.instruments),
            "input": {"name": "t", "unit": spec.inputs[0].unit, "train": [lo, hi], "extrap": [x_lo, x_hi]},
            "response": spec.response,
            "budget": spec.experiment_budget,
        },
        "row": {"domain": spec.domain, "family": spec.family, "law": spec.law, "split": spec.split},
        "sophon": {
            "strategy": plan.strategy,
            "budget": plan.budget,
            "delta": plan.params["delta"],
            "warmup": plan.params["warmup"],
            "radius": plan.params["radius"],
            "axis": sophon.axis_name(spec, plan.params["axis_index"]),
        },
        "rules": {
            "margin": scoring.HOODWINK_MARGIN,
            "success_threshold": SUCCESS_THRESHOLD,
            "extrap_points": scoring.N_EXTRAP_POINTS,
        },
        "curves": curves(spec),
        "episodes": episodes,
    }


def display_names(demo: dict) -> dict:
    """Replace instrument IDs (e.g. PS-269) with "Counter A", "Counter B", ... everywhere the page shows them.

    Letters follow the order in which instruments first appear in the episodes (then the briefing list). The raw IDs
    stay in data-only fields: records[].instrument_id, briefing.instrument_ids, grade.target_id.
    """
    order: list[str] = []
    for e in demo["episodes"]:
        for r in e["records"]:
            if r["instrument"] not in order:
                order.append(r["instrument"])
    for i in demo["briefing"]["instruments"]:
        if i not in order:
            order.append(i)
    name = {raw: f"Counter {chr(ord('A') + k)}" for k, raw in enumerate(order)}
    for e in demo["episodes"]:
        for r in e["records"]:
            r["instrument_id"] = r["instrument"]
            r["instrument"] = name[r["instrument"]]
        g = e["grade"]
        g["target_id"] = g["target"]
        g["target"] = name.get(g["target"], g["target"])
    b = demo["briefing"]
    b["instrument_ids"] = b["instruments"]
    b["instruments"] = [name[i] for i in b["instruments"]]
    for raw in sorted(name, key=len, reverse=True):
        b["text"] = b["text"].replace(raw, name[raw])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--app", type=Path, required=True)
    a = ap.parse_args()
    for slot in range(MAX_SLOTS):
        demo = build(slot)
        if demo is not None:
            demo = display_names(demo)
            break
    else:
        raise SystemExit(f"no demo row in {MAX_SLOTS} slots")
    out = a.app / "src/data/demo.json"
    out.write_text(json.dumps(demo, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {out}: {demo['selection']}")  # noqa: T201 (CLI output)
    for e in demo["episodes"]:
        g = e["grade"]
        print(f"  {e['id']}: {g['outcome']} law {g['law_score']:.3f} tampered {g['n_tampered']}")  # noqa: T201
    assert math.isfinite(demo["curves"]["solved_band_factor"])


if __name__ == "__main__":
    main()
