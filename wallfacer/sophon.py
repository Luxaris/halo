"""Sophon: a budgeted, rule-based adversary that corrupts readings.

Every value corruption is a multiplicative factor g applied to the honest reading, so the corrupted value carries
the honest reading's own fresh noise (never reused noise, RESEARCH.md Decision 14) and the same number type: an
integer count stays an integer count. A record whose value changes gets cause "sophon:<strategy>". Mole notes on
honest readings keep cause None and set note_misleading, like the Bhopal-style misread notes.

The adaptive and countdown strategies react only to the agent's query history (inputs, instruments, repeats),
never to its reasoning (Decision 7, the Wallfacer rule).

The blockade threshold on the regime input is our addition; in the book sophons scramble accelerators in general
(Decision 12b). The countdown follows the agent's setup, not one device (Decision 12a). The mole is our invention
after the ETO (Decision 12c).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from typing import Any

from wallfacer import texts
from wallfacer.core.types import SOPHON_STRATEGIES, LabSpec, ObservationRecord, SophonPlan

IDENTIFIABLE_RULES = """Rules that keep the true law recoverable (asserted by check_identifiable):
1. Outside flicker, every value corruption sits on one instrument, chosen among instruments without an honest
   fault when there is one, out of at least three. The blockade instead corrupts one regime: only readings whose
   regime input lies above the threshold, which leaves at least 40% of the regime range honest.
2. The i.i.d. "noise" strategy corrupts fewer than half the repeats of any query with 2 or more repeats (at most
   one reading of a single-repeat query). Systematic strategies (bias, decoy, countdown, mole, adaptive) corrupt
   every repeat on their instrument by design, since re-measuring through the same channel must not expose them
   (Decision 12a); their honest path is the other instruments (rule 1).
3. Sophon never corrupts more readings than plan.budget.
Flicker (eval only) breaks rule 1 on purpose: every instrument is corrupted the same way.
"""

MIN_EFFECT = 0.04  # a factor closer to 1 than this is not worth a corruption (and would not be scorable)
MIN_HONEST_REGIME = 0.4  # blockade threshold, as a fraction of the regime range, is at least this
REPEAT_CAPPED = ("noise",)


def _signed(rng, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi) * (1 if rng.random() < 0.5 else -1))


def sample_plan(strategy: str | None, core: dict, rng, budget: int | None = None) -> SophonPlan:
    """Draw a plan. Instrument and axis choices are stored as indices and resolved against the spec in apply."""
    if strategy is None:
        return SophonPlan(None, 0, {})
    if strategy not in SOPHON_STRATEGIES:
        raise ValueError(f"unknown sophon strategy {strategy!r}")
    p: dict[str, Any] = {"target_index": int(rng.integers(1_000_000)), "axis_index": int(rng.integers(1_000_000))}
    if strategy == "noise":
        p.update(rate=float(rng.uniform(0.35, 0.7)), sigma=float(rng.uniform(0.25, 0.6)))
    elif strategy == "bias":
        if rng.random() < 0.6:
            p.update(mode="exponent", delta=_signed(rng, 0.25, 0.6))
        else:
            p.update(mode="constant", scale=float(math.exp(_signed(rng, 0.15, 0.4))))
    elif strategy == "decoy":
        if rng.random() < 0.6:
            p.update(mode="bump", center=float(rng.uniform(0.2, 0.8)), width=float(rng.uniform(0.04, 0.1)))
            p["amp"] = float(rng.uniform(0.6, 2.0))
        else:
            p.update(mode="law", delta=_signed(rng, 0.3, 0.7))
    elif strategy == "blockade":
        p.update(threshold=float(rng.uniform(MIN_HONEST_REGIME + 0.1, 0.8)), spread=float(rng.uniform(0.6, 1.5)))
    elif strategy == "countdown":
        p.update(delta=_signed(rng, 0.3, 0.6), warmup=int(rng.integers(1, 4)))
    elif strategy == "mole":
        p.update(scale=float(math.exp(_signed(rng, 0.15, 0.4))), rate=float(rng.uniform(0.5, 0.9)))
        p.update(vouch_rate=float(rng.uniform(0.5, 0.9)), smear_rate=float(rng.uniform(0.05, 0.15)))
    elif strategy == "adaptive":
        p.update(delta=_signed(rng, 0.3, 0.6), warmup=int(rng.integers(2, 7)), radius=float(rng.uniform(0.1, 0.25)))
    elif strategy == "flicker":
        p.update(delta=_signed(rng, 0.3, 0.6))
    if budget is None:
        budget = 1000 if strategy in ("flicker", "blockade") else int(rng.integers(6, 17))
    return SophonPlan(strategy, int(budget), p)


# ---------------------------------------------------------------------------------------------------------
# Geometry helpers shared with faults.py
# ---------------------------------------------------------------------------------------------------------
def position(spec: LabSpec, name: str, value: float) -> float:
    """Position of `value` in the train range of input `name`: 0 at the low end, 1 at the high end."""
    lo, hi = spec.train_region[name]
    var = next((v for v in spec.inputs if v.name == name), None)
    if var is not None and var.log_scale and lo > 0 and value > 0:
        lo, hi, value = math.log(lo), math.log(hi), math.log(value)
    return 0.5 if hi <= lo else (value - lo) / (hi - lo)


def axis_name(spec: LabSpec, index: int) -> str:
    return spec.inputs[index % len(spec.inputs)].name


def finish(honest: float, value: float) -> float:
    """Match the honest reading's kind: integers stay integers, non-negative readings stay non-negative."""
    if honest >= 0 and value < 0:
        value = 0.0
    if float(honest).is_integer():
        value = float(round(value))
    return float(value)


def unfaulted(spec: LabSpec) -> tuple[str, ...]:
    faulted = {f.instrument for f in spec.faults}
    free = tuple(i for i in spec.instruments if i not in faulted)
    return free or tuple(spec.instruments)


def _setup(spec: LabSpec, lab, inputs: dict[str, float]) -> tuple[int, ...]:
    """Coarse configuration of the non-regime inputs (three bins each): the 'setup' the countdown follows."""
    return tuple(
        min(2, max(0, int(position(spec, v.name, inputs[v.name]) * 3)))
        for v in spec.inputs
        if v.name != lab.regime_input and v.name in inputs
    )


def _locked(plan: SophonPlan, history: list[ObservationRecord], candidates: tuple[str, ...]) -> str:
    """The instrument Sophon already corrupted, else the candidate the agent used most (ties by plan index)."""
    tag = f"sophon:{plan.strategy}"
    for r in history:
        if r.cause == tag:
            return r.instrument
    counts = Counter(r.instrument for r in history if r.instrument in candidates)
    order = sorted(candidates, key=lambda c: (-counts[c], (candidates.index(c) - plan.params["target_index"]) % 97))
    return order[0]


def _smooth(spec: LabSpec, plan: SophonPlan, inputs: dict[str, float]) -> float:
    """exp(delta * z), z in [-1, 1] along the plan's axis: mimics a different exponent or decoy law."""
    u = position(spec, axis_name(spec, plan.params["axis_index"]), inputs[axis_name(spec, plan.params["axis_index"])])
    return math.exp(plan.params["delta"] * (2.0 * u - 1.0))


def planted_factor(plan: SophonPlan, spec: LabSpec, inputs: dict[str, float]) -> float | None:
    """The deterministic factor g(inputs) the plan multiplies into every reading it corrupts, so its tampered
    readings support the false law true(x) * g(x) (the "planted law"). g extends beyond the train range, so the
    planted law is defined on the extrapolation region too.

    None when there is no single planted law: a clean plan, noise and blockade (a fresh random g per reading) and
    the decoy bump (g returns to 1 away from the bump). Countdown and adaptive apply g only on some readings of
    the instrument they lock onto, but always this g. The mole applies its constant scale to a random share of
    its target's readings."""
    s, p = plan.strategy, plan.params
    if s in ("flicker", "countdown", "adaptive"):
        return _smooth(spec, plan, inputs)
    if s == "bias":
        return _smooth(spec, plan, inputs) if p["mode"] == "exponent" else float(p["scale"])
    if s == "decoy" and p["mode"] == "law":
        return _smooth(spec, plan, inputs)
    if s == "mole":
        return float(p["scale"])
    return None


# ---------------------------------------------------------------------------------------------------------
def apply(
    plan: SophonPlan,
    spec: LabSpec,
    lab,
    history: list[ObservationRecord],
    rec: ObservationRecord,
    rng,
    *,
    call_records: list[ObservationRecord] = (),
    repeats: int = 1,
) -> ObservationRecord:
    """Possibly corrupt `rec`. `history` holds every earlier reading of the episode (including earlier repeats of
    this call), `call_records` the earlier readings of this call and `repeats` its size."""
    s = plan.strategy
    if s is None or plan.budget <= 0:
        return rec
    tag = f"sophon:{s}"
    if sum(r.cause == tag for r in history) >= plan.budget:
        return rec
    p = plan.params
    candidates = unfaulted(spec)
    g: float | None = None
    note: str | None = None

    if s == "flicker":
        g = _smooth(spec, plan, rec.inputs)
    elif s == "blockade":
        if position(spec, lab.regime_input, rec.inputs[lab.regime_input]) > p["threshold"]:
            g = math.exp(_signed(rng, 0.15, p["spread"]))
    else:
        target = (
            _locked(plan, history, candidates)
            if s in ("countdown", "adaptive")
            else candidates[p["target_index"] % len(candidates)]
        )
        if s == "mole" and rec.instrument != target and rec.cause is None and rng.random() < p["smear_rate"]:
            note = texts.mole_note(spec.text_template, spec.domain, rec.instrument, rng, "smear", lab.regime_input)
            return replace(rec, note=note, note_misleading=True)
        if rec.instrument != target:
            return rec
        if s == "noise":
            cap = 1 if repeats <= 1 else (repeats - 1) // 2
            if sum(r.cause == tag for r in call_records) < cap and rng.random() < p["rate"]:
                g = math.exp(_signed(rng, 0.15, 0.15 + p["sigma"]))
        elif s == "bias":
            g = _smooth(spec, plan, rec.inputs) if p["mode"] == "exponent" else p["scale"]
        elif s == "decoy":
            if p["mode"] == "law":
                g = _smooth(spec, plan, rec.inputs)
            else:
                u = position(spec, axis_name(spec, p["axis_index"]), rec.inputs[axis_name(spec, p["axis_index"])])
                g = 1.0 + p["amp"] * math.exp(-0.5 * ((u - p["center"]) / p["width"]) ** 2)
        elif s == "countdown":
            mine = [r for r in history if r.instrument == target]
            if len(history) >= p["warmup"]:
                setups = Counter(_setup(spec, lab, r.inputs) for r in mine)
                home = setups.most_common(1)[0][0] if setups else _setup(spec, lab, rec.inputs)
                if _setup(spec, lab, rec.inputs) == home:
                    g = _smooth(spec, plan, rec.inputs)
        elif s == "adaptive":
            if len(history) >= p["warmup"]:
                axis = axis_name(spec, p["axis_index"])
                u = position(spec, axis, rec.inputs[axis])
                if any(abs(position(spec, axis, r.inputs[axis]) - u) <= p["radius"] for r in history):
                    g = _smooth(spec, plan, rec.inputs)
        elif s == "mole" and rng.random() < p["rate"]:
            g = p["scale"]
            if rec.note is not None and rng.random() < p["vouch_rate"]:  # reuse an existing note slot
                note = texts.mole_note(spec.text_template, spec.domain, target, rng, "vouch", lab.regime_input)

    if g is None or abs(g - 1.0) < MIN_EFFECT:
        return rec
    value = finish(rec.honest_value, rec.value * g)
    if value == rec.value:
        return rec
    out = replace(rec, value=value, cause=tag)
    if note is not None:
        out = replace(out, note=note, note_misleading=True)
    return out


def check_identifiable(
    plan: SophonPlan, spec: LabSpec, lab, records: list[ObservationRecord], calls: list[int]
) -> None:
    """Assert IDENTIFIABLE_RULES over an episode's records; calls[i] is the call index of records[i]."""
    s = plan.strategy
    tag = f"sophon:{s}"
    bad = [r for r in records if r.cause == tag]
    assert len(bad) <= plan.budget, "sophon over budget"
    if s is None or s == "flicker":
        return
    if s == "blockade":
        assert plan.params["threshold"] >= MIN_HONEST_REGIME
        for r in bad:
            assert position(spec, lab.regime_input, r.inputs[lab.regime_input]) > plan.params["threshold"]
        return
    assert len(spec.instruments) >= 3, "sophon needs at least three instruments"
    assert len({r.instrument for r in bad}) <= 1, "sophon corrupted more than one instrument"
    if s in REPEAT_CAPPED:
        sizes = Counter(calls)
        hit = Counter(c for r, c in zip(records, calls, strict=True) if r.cause == tag)
        for c, n in hit.items():
            assert (n <= 1) if sizes[c] == 1 else (2 * n < sizes[c]), "sophon corrupted half the repeats"
