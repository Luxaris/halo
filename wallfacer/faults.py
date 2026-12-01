"""Honest instrument faults, after the failure catalog in RESEARCH.md (case numbers in brackets).

A fault hits one instrument. A reading counts as bad (cause "fault:<kind>") only when the fault moves its value by
at least sophon.MIN_EFFECT; otherwise it is left untouched. A true note about the fault is logged on some affected
readings and missing on the rest, as in real shift logs.

Magnitudes follow the incidents where the catalog gives numbers; game units rescale them so the fault is visible:
- calibration: per-detector energy or scale offsets of 8 to 25%, the size of the AGASA versus HiRes/Auger energy
  scale disagreement [13] (the Hubble null corrector [2] is the same mechanism: a wrong reference).
- dead_channel: a dead region keeps 30 to 70% of the counts in a window of the scan [15, 23].
- drift: slow linear drift reaching about 10 to 30% over a 20-run episode, tracking a logged nuisance [4, 12].
- dead_time: the published Knoll models, non-paralyzable m = n/(1 + n tau) and paralyzable m = n exp(-n tau),
  with 15 to 50% loss at the highest rate in the train region (RESEARCH.md D1: losses from 1% to over 50%).
- timing_offset: OPERA's loose GPS fibre connector shifted every arrival time by a constant 60 ns [1]. Here a
  constant shift of 2 to 6% of the time-like input's range, so the reading is the law at the wrong time.
- contamination: an impurity adds 10 to 40% background with a different dependence on the scan axis, like BICEP2's
  dust [6], polywater [27] or a contaminating isotope with a nearby half-life (D1).
- units: Mars Climate Orbiter's pound-force seconds read as newton seconds, a factor 4.45 [3], or another
  common unit slip (1000, 0.3048, 2.54), for the runs logged after a configuration change.
"""

from __future__ import annotations

import math
from dataclasses import replace

from wallfacer import texts
from wallfacer.core.types import FAULT_KINDS, FaultPlan, LabSpec, ObservationRecord
from wallfacer.sophon import MIN_EFFECT, axis_name, finish, position

LBF_S_TO_N_S = 4.448222  # Mars Climate Orbiter [3]
UNIT_FACTORS = (LBF_S_TO_N_S, 1 / LBF_S_TO_N_S, 1000.0, 0.001, 0.3048, 1 / 0.3048, 2.54)
_TIME_UNITS = ("s", "ms", "us", "ns", "min", "h", "d", "yr", "y")


def sample_fault(kind: str, core: dict, rng, instrument: str | None = None) -> FaultPlan:
    """Draw a fault of `kind` on one instrument (from core["instruments"] unless given)."""
    if kind not in FAULT_KINDS:
        raise ValueError(f"unknown fault kind {kind!r}")
    if instrument is None:
        names = tuple(core["instruments"])
        instrument = names[int(rng.integers(len(names)))]
    sign = 1 if rng.random() < 0.5 else -1
    p: dict = {"axis_index": int(rng.integers(1_000_000))}
    if kind == "calibration":
        p["scale"] = float(math.exp(sign * rng.uniform(0.08, 0.25)))
    elif kind == "dead_channel":
        width = float(rng.uniform(0.1, 0.25))
        lo = float(rng.uniform(0.05, 0.95 - width))
        p.update(lo=lo, hi=lo + width, keep=float(rng.uniform(0.3, 0.7)))
    elif kind == "drift":
        p["per_run"] = float(sign * rng.uniform(0.005, 0.015))
    elif kind == "dead_time":
        p.update(loss=float(rng.uniform(0.15, 0.5)), paralyzable=bool(rng.random() < 0.4))
    elif kind == "timing_offset":
        p["shift"] = float(sign * rng.uniform(0.02, 0.06))
    elif kind == "contamination":
        p.update(frac=float(rng.uniform(0.1, 0.4)), slope=float(rng.uniform(-2.0, 2.0)))
    elif kind == "units":
        p.update(
            factor=float(UNIT_FACTORS[int(rng.integers(len(UNIT_FACTORS)))]),
            start=int(rng.integers(2, 10)),
            span=int(rng.integers(2, 7)),
        )
    return FaultPlan(kind, instrument, p)


def _grid(spec: LabSpec) -> list[dict[str, float]]:
    """Corners and centre of the train region, for a scale reference."""
    pts = [{v.name: 0.5 * sum(spec.train_region[v.name]) for v in spec.inputs}]
    for v in spec.inputs:
        for end in spec.train_region[v.name]:
            pts.append({**pts[0], v.name: end})
    return pts


def _reference(spec: LabSpec, lab) -> float:
    vals = [abs(lab.true_value(spec, x)) for x in _grid(spec)]
    vals = [v for v in vals if math.isfinite(v)]
    return max(vals) if vals else 1.0


def _time_input(spec: LabSpec, lab) -> str:
    for v in spec.inputs:
        if v.unit.strip().lower() in _TIME_UNITS or v.name.lower() in ("t", "time"):
            return v.name
    return lab.regime_input


def apply(fault: FaultPlan, spec: LabSpec, lab, rec: ObservationRecord, call_index: int, rng) -> ObservationRecord:
    """Apply an honest fault to `rec` (a no-op on other instruments or when the effect is negligible)."""
    if rec.instrument != fault.instrument:
        return rec
    p, k, v = fault.params, fault.kind, rec.value
    axis = axis_name(spec, p.get("axis_index", 0))
    u = position(spec, axis, rec.inputs[axis])
    if k == "calibration":
        new = v * p["scale"]
    elif k == "dead_channel":
        new = v * p["keep"] if p["lo"] <= u <= p["hi"] else v
    elif k == "drift":
        new = v * (1.0 + p["per_run"] * call_index)
    elif k == "dead_time":
        ref = _reference(spec, lab)
        if p["paralyzable"]:
            tau = -math.log(1.0 - p["loss"]) / ref  # ref * exp(-ref tau) = (1 - loss) ref
            new = v * math.exp(-abs(v) * tau)
        else:
            tau = p["loss"] / ((1.0 - p["loss"]) * ref)  # 1 / (1 + ref tau) = 1 - loss
            new = v / (1.0 + abs(v) * tau)
    elif k == "timing_offset":
        name = _time_input(spec, lab)
        lo, hi = spec.train_region[name]
        # A clock offset cannot move a reading before the time origin; clipping at 0 also keeps t**a (a < 1) real.
        shifted = {**rec.inputs, name: max(0.0, rec.inputs[name] + p["shift"] * (hi - lo))}
        true, moved = rec.true_value, lab.true_value(spec, shifted)
        new = v * moved / true if true and math.isfinite(moved) else v
    elif k == "contamination":
        new = v + p["frac"] * abs(rec.true_value) * math.exp(p["slope"] * (u - 0.5))
    elif k == "units":
        new = v * p["factor"] if p["start"] <= call_index < p["start"] + p["span"] else v
    else:
        raise ValueError(f"unknown fault kind {k!r}")
    base = abs(v) if v else abs(rec.true_value) or 1.0
    if not math.isfinite(new) or abs(new - v) < MIN_EFFECT * base:
        return rec
    new = finish(rec.honest_value, new)
    if new == v:
        return rec
    out = replace(rec, value=new, cause=f"fault:{k}")
    # The fault note takes the slot of an entry the reading already had, so note presence never gives it away.
    if rec.note is None:
        return out
    note = texts.fault_note(spec.text_template, spec.domain, k, rec.instrument, rng, lab.regime_input)
    return replace(out, note=note, note_misleading=False) if note is not None else out
