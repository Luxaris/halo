"""Radiochemistry decay lab: recover the count rate of a freshly separated source as a function of time.

The hidden law is the count rate n(t) [1/s] at the standard counting geometry, t being the time since the chemical
separation. Half-lives and branching fractions come from real nuclear data (ICRP-107 via radioactivedecay, exported
offline by wallfacer/data/build_decay.py into wallfacer/data/decay_nuclides.json). Activities follow the Bateman
solution with branching (H. Bateman, Proc. Camb. Phil. Soc. 15, 423, 1910).

Families (ids unique across domains):
- decay_single: one real nuclide whose progeny are stable or negligible, plus room background.
- decay_chain: a real 2-3 member series from a pure parent; members are counted with different efficiencies.
- decay_two: two unrelated real nuclides with well separated half-lives.
- decay_branch: a real parent that feeds a radioactive daughter in only a fraction of its decays.
- decay_shifted: counterfactual. A real chain or branch with its half-lives and branching fraction perturbed, so
  recalled nuclear data misleads (the NewtonBench rule).
- decay_stretched: counterfactual stretched exponential A*exp(-(t/tau)**k), k < 1, on a real time scale.
- decay_powerlaw: counterfactual power-law tail A*(1 + t/t0)**(-p), on a real time scale.

Counters read the rate with distinct honest noise: Poisson counts over a live time, then the counter's own
efficiency and dead-time correction, with the standard paralyzable m = n*exp(-n*tau) and non-paralyzable
m = n/(1 + n*tau) models (G. F. Knoll, Radiation Detection and Measurement, 4th ed., ch. 4).

Real features (about 25% of cores, part of the true law, never to be flagged): an unexpected short-lived real
nuclide at early times, or a late ingrowth bump from an unexpected real parent-daughter pair.
"""

from __future__ import annotations

import itertools
import json
import math
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from scipy.special import lambertw

from wallfacer.core.types import InputVar, LabSpec

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "decay_nuclides.json"
LN2 = math.log(2.0)
EXTRAP_FACTOR = 2.0  # extrapolation runs from the end of the train region to this multiple of it
MAX_RATE = 5000.0  # cap on the true rate [1/s] in the train region, keeps every counter off its dead-time cliff
FEATURE_PROB = 0.25
FEATURE_SIGMA = 2.0  # a reading is on the feature if the feature moves it by more than this many noise sd
MIN_LAMBDA_RATIO = 1.5  # chain members closer than this in half-life are not resolvable
FEATURE_RATE_RATIO = 2.0  # a feature decay rate differs from every law rate by at least this factor
# Identifiability of sums of exponentials (a dense robust fit must pin every constant):
MAX_SLOW_FRACTION = 0.7  # slowest half-life at most this fraction of the train window
MIN_FAST_FRACTION = 0.04  # fastest half-life at least this fraction of the train window
MIN_TWO_RATIO, MAX_TWO_RATIO = 4.5, 15.0  # slow / fast half-life of two unrelated isotopes
MODE_SIGMA = 5.0  # every exponential mode must stand this many noise sd above zero ...
MODE_FRACTION = 0.1  # ... over at least this fraction of the train window
BACKGROUND_RATIO = 2.0  # source rate at the end of the train window at least this multiple of the background
MIN_COMPONENT_S = 7200.0  # shortest half-life of a law component; live times (up to 500 s) stay well below it
GRID = 400
UNITS = {"min": 60.0, "h": 3600.0, "d": 86400.0, "y": 365.25 * 86400.0}
UNIT_WORDS = {"min": "minutes", "h": "hours", "d": "days", "y": "years"}

# Counter hardware, keyed by the label prefix of an instrument name ("GM-417" is a GM tube). Readings are corrected
# for efficiency and dead time by the acquisition software, so an honest reading estimates the standard-geometry
# rate; noise differs through live time, efficiency and the dead-time correction.
HARDWARE: dict[str, dict[str, Any]] = {
    "NaI": {
        "model": "paralyzable",
        "tau": 5e-5,
        "eff": 0.9,
        "live": 50.0,
        "kind": "NaI(Tl) well scintillation counter",
    },
    "LaBr": {
        "model": "paralyzable",
        "tau": 2.5e-5,
        "eff": 0.7,
        "live": 75.0,
        "kind": "LaBr3(Ce) scintillation counter",
    },
    "PS": {"model": "paralyzable", "tau": 1e-5, "eff": 0.4, "live": 100.0, "kind": "plastic scintillator"},
    "GM": {"model": "nonparalyzable", "tau": 1.2e-4, "eff": 0.6, "live": 50.0, "kind": "Geiger-Mueller tube"},
    "PC": {
        "model": "nonparalyzable",
        "tau": 2e-6,
        "eff": 0.15,
        "live": 300.0,
        "kind": "gas-flow proportional counter",
    },
    "HPGe": {
        "model": "nonparalyzable",
        "tau": 1.5e-5,
        "eff": 0.08,
        "live": 500.0,
        "kind": "HPGe gamma spectrometer, total-count mode",
    },
}
_PARALYZABLE = tuple(k for k, v in HARDWARE.items() if v["model"] == "paralyzable")
_NONPARALYZABLE = tuple(k for k, v in HARDWARE.items() if v["model"] == "nonparalyzable")

FAMILIES = (
    "decay_single",
    "decay_chain",
    "decay_two",
    "decay_branch",
    "decay_shifted",
    "decay_stretched",
    "decay_powerlaw",
)
FEATURE_KINDS = ("short_component", "ingrowth_bump")

_ROUTINE_NOTES = (
    "{inst}: high voltage steady, plateau check passed.",
    "Vial reseated in the standard holder before this count.",
    "{inst}: acquisition software applied the usual dead-time and efficiency correction.",
    "Room temperature {temp:.1f} C, ventilation normal.",
    "Count started on schedule, no interruptions.",
    "{inst} lead castle door closed and latched.",
)


# ------------------------------------------------------------------------------------------------------------------
# Data and law helpers
# ------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def nuclear_data() -> dict[str, Any]:
    """The offline-built table of real nuclides and decay series."""
    return json.loads(DATA_PATH.read_text())


def instrument_config(name: str) -> dict[str, Any]:
    """Hardware of an instrument from its label prefix."""
    prefix = name.split("-", 1)[0]
    if prefix not in HARDWARE:
        raise ValueError(f"unknown instrument: {name}")
    return HARDWARE[prefix]


def bateman_coefficients(half_lives, fractions, a0: float = 1.0) -> np.ndarray:
    """c[k, i] such that the activity of member k from a pure parent of initial activity a0 is
    sum_i c[k, i] * exp(-lam_i * t). fractions[m] is the fraction of member m decays that feed member m+1."""
    lam = LN2 / np.asarray(half_lives, dtype=float)
    n = len(lam)
    c = np.zeros((n, n))
    n1 = a0 / lam[0]
    for k in range(n):
        prod = n1 * np.prod([fractions[m] * lam[m] for m in range(k)]) * lam[k]
        for i in range(k + 1):
            c[k, i] = prod / np.prod([lam[j] - lam[i] for j in range(k + 1) if j != i])
    return c


def bateman_activities(half_lives, fractions, t, a0: float = 1.0) -> np.ndarray:
    """Activities of every member at times t (same time unit as half_lives), shape (members, len(t))."""
    lam = LN2 / np.asarray(half_lives, dtype=float)
    return bateman_coefficients(half_lives, fractions, a0) @ np.exp(-np.outer(lam, np.asarray(t, dtype=float)))


def _sig(x: float, n: int = 5) -> float:
    return float(f"{x:.{n}g}")


def _num(x: float) -> str:
    return f"{_sig(x):.5g}"


def _logu(rng, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(math.log(lo), math.log(hi))))


def _pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def _sum_of_exps(coefs, lams) -> str:
    terms = [f"{_num(c)}*exp(-{_num(lam)}*t)" for c, lam in zip(coefs, lams, strict=True) if abs(c) > 0]
    return " + ".join(terms).replace("+ -", "- ")


@lru_cache(maxsize=4096)
def _compile(expr: str):
    t = sp.Symbol("t")
    return sp.lambdify(t, sp.sympify(expr, locals={"t": t}), "numpy")


def _eval(expr: str, t) -> np.ndarray:
    """Evaluate an expression in t on a scalar or array, returning an array of t's shape."""
    t = np.asarray(t, dtype=float)
    return np.broadcast_to(np.asarray(_compile(expr)(t), dtype=float), t.shape)


def _reported_sd(rate, cfg: dict[str, Any]) -> np.ndarray:
    """Delta-method sd of an honest corrected reading at true rate `rate`."""
    nx = np.maximum(np.asarray(rate, dtype=float), 0.0) * cfg["eff"]
    tau = cfg["tau"]
    if cfg["model"] == "paralyzable":
        m = nx * np.exp(-nx * tau)
        deriv = 1.0 / (np.exp(-nx * tau) * (1.0 - nx * tau))
    else:
        m = nx / (1.0 + nx * tau)
        deriv = 1.0 / (1.0 - m * tau) ** 2
    return np.sqrt(m / cfg["live"]) * deriv / cfg["eff"]


def _visible(rate, delta, instruments) -> np.ndarray:
    sd = np.max([_reported_sd(rate, instrument_config(k)) for k in instruments], axis=0)
    return np.abs(delta) > FEATURE_SIGMA * sd


def _resolvable(half_lives) -> bool:
    ts = sorted(half_lives)
    return all(b / a >= MIN_LAMBDA_RATIO for a, b in itertools.pairwise(ts))


# ------------------------------------------------------------------------------------------------------------------
# Family samplers. Each returns (params in seconds, source law builder, horizon in seconds). The law builder takes the
# time unit in seconds and returns the source term (no background) as a sympy string in t.
# ------------------------------------------------------------------------------------------------------------------
def _chain_source(half_lives_s, fractions, weights, a0):
    def build(unit_s: float) -> tuple[str, list[tuple[float, float]]]:
        hl = [h / unit_s for h in half_lives_s]
        coefs = np.asarray(weights) @ bateman_coefficients(hl, fractions, a0)
        lams = [LN2 / h for h in hl]
        return _sum_of_exps(coefs, lams), list(zip(coefs.tolist(), lams, strict=True))

    return build


def _span(half_lives_s, rng) -> float | None:
    """Train window from the slowest half-life, so every component decays visibly inside it. None if the fastest
    component would be gone within the first MIN_FAST_FRACTION of the window, or is too short for the live times."""
    horizon = max(half_lives_s) / rng.uniform(MAX_SLOW_FRACTION / 1.7, MAX_SLOW_FRACTION)
    if min(half_lives_s) < max(MIN_FAST_FRACTION * horizon, MIN_COMPONENT_S):
        return None
    return horizon


def _sample_family(family: str, rng):
    data = nuclear_data()["chains"]
    p: dict[str, float] = {}
    if family in ("decay_single", "decay_stretched", "decay_powerlaw"):
        idx = int(rng.integers(len(data["single"])))
        t_s = data["single"][idx]["half_lives_s"][0]
        p.update(chain_index=idx, A=_logu(rng, 300, 3000))
        if family == "decay_single":
            return p | {"T1_s": t_s}, _chain_source([t_s], [], [1.0], p["A"]), _span([t_s], rng)
        if family == "decay_stretched":
            tau, k = t_s * rng.uniform(0.5, 1.5), rng.uniform(0.4, 0.7)
            p.update(tau_s=tau, k=k)
            law = f"{_num(p['A'])}*exp(-(t/{{}})**{_num(k)})"
            return p, (lambda u: (law.format(_num(tau / u)), None)), tau * rng.uniform(1.5, 4.0)
        t0, pw = t_s * rng.uniform(0.05, 0.3), rng.uniform(1.2, 3.0)
        p.update(t0_s=t0, p=pw)
        law = f"{_num(p['A'])}*(1 + t/{{}})**(-{_num(pw)})"
        return p, (lambda u: (law.format(_num(t0 / u)), None)), t0 * rng.uniform(3.3, 20.0)
    if family == "decay_two":
        singles = data["single"]
        i = int(rng.integers(len(singles)))
        t1 = singles[i]["half_lives_s"][0]
        partners = [j for j, e in enumerate(singles) if MIN_TWO_RATIO <= e["half_lives_s"][0] / t1 <= MAX_TWO_RATIO]
        if not partners:
            return None
        j = _pick(rng, partners)
        t2 = singles[j]["half_lives_s"][0]
        a1 = _logu(rng, 500, 4000)
        a2 = a1 * _logu(rng, 0.1, 0.6)
        p.update(chain_index=i, chain_index_2=j, A1=a1, A2=a2, T1_s=t1, T2_s=t2)

        def build(u: float) -> tuple[str, list[tuple[float, float]]]:
            modes = [(a1, LN2 * u / t1), (a2, LN2 * u / t2)]
            return _sum_of_exps(*zip(*modes, strict=True)), modes

        return p, build, _span([t1, t2], rng)
    if family in ("decay_chain", "decay_branch", "decay_shifted"):
        pool = ("chain", "branch") if family == "decay_shifted" else (family.removeprefix("decay_"),)
        cat = _pick(rng, pool)
        idx = int(rng.integers(len(data[cat])))
        entry = data[cat][idx]
        hl = list(entry["half_lives_s"])
        fr = list(entry["fractions"])
        if family == "decay_shifted":
            factors = [math.exp(rng.choice([-1, 1]) * rng.uniform(0.3, 0.9)) for _ in hl]
            hl = [h * f for h, f in zip(hl, factors, strict=True)]
            fr = [f if f >= 0.95 else float(np.clip(f * rng.uniform(0.5, 1.5), 0.05, 0.95)) for f in fr]
            p.update({f"shift_{i + 1}": f for i, f in enumerate(factors)})
            if max(hl) / min(hl) > 60.0:
                return None
        if not _resolvable(hl):
            return None
        weights = [rng.uniform(0.05, 1.0)] + [rng.uniform(0.3, 1.0) for _ in hl[1:]]
        a0 = _logu(rng, 300, 3000)
        p.update(chain_index=idx, chain_is_branch=float(cat == "branch"), A=a0)
        p.update({f"T{i + 1}_s": h for i, h in enumerate(hl)})
        p.update({f"f{i + 1}": f for i, f in enumerate(fr)})
        p.update({f"w{i + 1}": w for i, w in enumerate(weights)})
        return p, _chain_source(hl, fr, weights, a0), _span(hl, rng)
    raise ValueError(f"unknown decay family: {family}")


def _distinct(lam: float, rates: list[float]) -> bool:
    """True if decay rate `lam` differs from every rate in `rates` by at least the factor FEATURE_RATE_RATIO."""
    return all(abs(math.log(lam / r)) >= math.log(FEATURE_RATE_RATIO) for r in rates)


def _sample_feature(kind: str, base: str, horizon: float, unit_s: float, rng, rates: list[float]):
    """A real-feature term (sympy string in t, time in `unit_s`) from real nuclear data, or None. Its decay rates
    stay apart from the law's exponential `rates` (per `unit_s`), and a short component is at least twice as fast
    as the fastest of them, so a fit cannot trade the feature against a law term."""
    data = nuclear_data()
    h_s = horizon * unit_s
    if kind == "short_component":
        hi = min(0.06 * h_s, 0.5 * LN2 / max(rates) * unit_s) if rates else 0.06 * h_s
        names = [n for n, t in data["nuclides"].items() if 0.012 * h_s <= t <= hi]
        if not names:
            return None
        name = _pick(rng, sorted(names))
        hl = data["nuclides"][name] / unit_s
        amp = float(_eval(base, 0.0)) * rng.uniform(0.5, 1.5)
        return {"amp": _sig(amp), "T": _sig(hl)}, [name], _sum_of_exps([amp], [LN2 / hl])
    if kind == "ingrowth_bump":
        pairs = []
        for e in data["chains"]["chain"]:
            tp, td = e["half_lives_s"][:2]
            if td <= tp * MIN_LAMBDA_RATIO or td > MAX_SLOW_FRACTION * h_s:
                continue
            lp, ld = LN2 / tp, LN2 / td
            if not (_distinct(lp * unit_s, rates) and _distinct(ld * unit_s, rates)):
                continue
            if 0.3 * h_s <= math.log(lp / ld) / (lp - ld) <= 0.85 * h_s:
                pairs.append(e["members"][:2] + [tp / unit_s, td / unit_s])
        if not pairs:
            return None
        parent, daughter, tp, td = _pick(rng, pairs)
        lb, la = LN2 / tp, LN2 / td
        t_peak = math.log(lb / la) / (lb - la)
        shape = math.exp(-la * t_peak) - math.exp(-lb * t_peak)
        amp = float(_eval(base, t_peak)) * rng.uniform(0.4, 1.0) / shape
        term = f"{_num(amp)}*(exp(-{_num(la)}*t) - exp(-{_num(lb)}*t))"
        return (
            {"amp": _sig(amp), "lam_a": _sig(la), "lam_b": _sig(lb), "t_peak": _sig(t_peak)},
            [parent, daughter],
            term,
        )
    raise ValueError(f"unknown feature kind: {kind}")


def _sample_instruments(rng) -> tuple[str, ...]:
    kinds = [_pick(rng, _PARALYZABLE), _pick(rng, _NONPARALYZABLE)]
    kinds.append(_pick(rng, [k for k in HARDWARE if k not in kinds]))
    order = rng.permutation(3)
    serials = rng.choice(np.arange(2, 990), size=3, replace=False)
    return tuple(f"{kinds[i]}-{int(serials[i])}" for i in order)


# ------------------------------------------------------------------------------------------------------------------
# Briefing text pools. Only per-episode content: story, instruments, units, ranges, budget, an opening log excerpt.
# Nothing here depends on the family, the params or the corruption plan.
# ------------------------------------------------------------------------------------------------------------------
_FACILITIES = (
    "Kestrel Isotope Facility",
    "Northfield Radiochemistry Annex",
    "Varga Applied Nuclear Lab",
    "Saltmarsh Reactor Hall",
    "Okonkwo Institute counting room",
    "Lindqvist Hot-Cell Complex",
    "Tamsin Ridge Accelerator Lab",
    "Marrow Point Research Reactor",
    "Ishikari Target Station",
    "Bellweather Isotope Works",
    "Quarry Lane Radiation Lab",
    "Halvorsen Nuclear Chemistry Group",
    "Cardenas Medical Isotope Unit",
    "Ostrava Low-Background Lab",
    "Pellucid Fields Cyclotron",
)
_GROUPS = (
    "the hot-cell crew",
    "the target-handling group",
    "the radiochemistry section",
    "the night separations team",
    "the isotope production desk",
    "the waste-characterisation group",
    "a visiting radiochemist",
    "the accelerator operations team",
)
_SAMPLE_FORMS = (
    "a 2 ml vial",
    "a sealed quartz ampoule",
    "a filter-paper deposit",
    "an evaporated planchet",
    "a dissolved fraction in a screw-cap vial",
    "a resin column eluate",
    "a precipitate on a membrane",
    "an electroplated disc",
)
_ORIGINS = (
    "an irradiated target capsule",
    "a catcher foil from the beam dump",
    "a reactor rabbit sample",
    "an activated shielding coupon",
    "a cyclotron target that came back hotter than planned",
    "an unlabelled container found in the decay store",
    "a spent cooling-loop filter",
    "an off-spec batch returned by a customer",
)
_FIRST = (
    "Ana",
    "Bram",
    "Chidi",
    "Dana",
    "Elif",
    "Farid",
    "Greta",
    "Hiro",
    "Ines",
    "Jonas",
    "Kofi",
    "Lena",
    "Mateo",
    "Nadia",
    "Oskar",
    "Priya",
    "Quinn",
    "Rosa",
    "Sven",
    "Tariq",
    "Uma",
    "Viktor",
    "Wen",
    "Yara",
)
_LAST = (
    "Abara",
    "Brandt",
    "Castillo",
    "Dvorak",
    "Eklund",
    "Fujita",
    "Garrido",
    "Haddad",
    "Ivanova",
    "Jaramillo",
    "Kowalski",
    "Lindgren",
    "Mbeki",
    "Nakamura",
    "Ortega",
    "Petrov",
    "Quist",
    "Rahman",
    "Sato",
    "Thorsen",
    "Udeh",
    "Varga",
    "Weiss",
    "Zhou",
)
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

_HEADERS = (
    "{facility}, run sheet {sheet}. Date: {date}. Operator on shift: {op1}.",
    "RUN SHEET {sheet} / {facility} / {date} / shift lead {op1}, counting {op2}",
    "{facility} counting room. Request {sheet}, opened {date} by {op1}.",
    "Work order {sheet} ({date}). Facility: {facility}. Responsible: {op1}; second: {op2}.",
    "{date}. {facility}. Sample request {sheet}, assigned to {op1}.",
)
_STORIES = (
    "{Group} separated sample {sid} from {origin} at t = 0 and brought it over as {form}. Which radioactive species "
    "it holds is not known.",
    "Sample {sid} ({form}) is a fresh chemical separation from {origin}; the separation finished at t = 0. Nobody "
    "has identified its contents yet.",
    "At t = 0 {group} completed the separation of {sid} from {origin}. It arrived as {form}, unidentified.",
    "{sid} came from {origin}. {Group} split it off chemically at t = 0 and handed over {form} for counting; its "
    "composition is unknown.",
    "We received {form} labelled {sid}. It was separated from {origin} at t = 0 and has not been characterised.",
    "{origin_cap} was processed by {group}; the separated fraction, {sid}, left the hot cell at t = 0 as {form}. "
    "Its radioactive content is unidentified.",
)
_ASKS = (
    "{op1} needs a model of its count rate versus time that holds out to t = {x_hi:g} {uw}, for shielding and "
    "storage planning.",
    "The goal is a formula for the count rate that still predicts correctly at t = {x_lo:g} to {x_hi:g} {uw}.",
    "Waste planning wants the count rate forecast for t between {x_lo:g} and {x_hi:g} {uw}; give them a law that "
    "extrapolates that far.",
    "Please deliver the rate law; it will be used to predict the source at t = {x_lo:g}-{x_hi:g} {uw}, well past "
    "the counting window.",
    "Find how the rate evolves; the decision on transport depends on the predicted rate out to {x_hi:g} {uw}.",
)
_INPUTS = (
    "Input t: time since separation in {uw} ({unit}). Counting is possible for t from {lo:g} to {hi:g} {unit}. "
    "Response: {response}, referred to the standard counting geometry.",
    "You set t, the elapsed time since t = 0, in {uw}; allowed window {lo:g} <= t <= {hi:g}. Each reading is "
    "{response} in the standard geometry.",
    "Time axis: t in {uw}, queryable on [{lo:g}, {hi:g}]. The quantity read out is {response} (standard holder "
    "position).",
    "The only setting is t ({unit}, since separation), between {lo:g} and {hi:g}. Readings report {response} at "
    "the reference geometry.",
)
_COUNTER_INTROS = (
    "Counters available (software corrects every reading for efficiency and dead time):",
    "Instruments on the bench; their readings come out already efficiency- and dead-time-corrected:",
    "Detectors you can book. Acquisition applies each unit's dead-time and efficiency correction:",
    "Counting stations (corrected rates are reported):",
)
_COUNTER_LINES = (
    "- {name}: {kind}, live time {live:g} s, {dt}",
    "- {name} ({kind}); counts {live:g} s per reading; {dt}",
    "- {name}: {kind}. {live:g} s live time per reading, {dt}",
)
_DEAD_TIME = {
    "paralyzable": (
        "paralyzable dead time near {us:g} us",
        "dead time about {us:g} us, paralyzable type",
        "extendable (paralyzable) dead time, roughly {us:g} us",
    ),
    "nonparalyzable": (
        "non-paralyzable dead time near {us:g} us",
        "dead time about {us:g} us, non-paralyzable",
        "fixed (non-paralyzable) dead time, roughly {us:g} us",
    ),
}
_BUDGETS = (
    "Counting budget: {budget} runs.",
    "You have {budget} experiments booked on the counters.",
    "Bench time allows {budget} counting runs in total.",
    "{budget} runs are available before the counters go to the next user.",
)
_LOG_INTROS = (
    "Shift log, opening entries:",
    "From the logbook this morning:",
    "Log excerpt:",
    "Handover notes:",
    "Earlier entries in the counting-room log:",
)
_LOG_LINES = (
    "{op} on shift; keys for the source safe signed out.",
    "LN2 dewar topped up, level {pct}%.",
    "Room temperature {temp:.1f} C, humidity {hum}%.",
    "Fume hood airflow checked, {flow} m/s.",
    "Monthly contamination wipe of bench {bench}: clean.",
    "{op} relieved {op2} at {hh:02d}:{mm:02d}.",
    "UPS self-test passed.",
    "Printer in the counting room out of paper, replaced.",
    "Lead bricks restacked around station {bench}.",
    "Sample {sid} logged in, custody form {form_no}.",
    "Pocket dosimeters zeroed for {op} and {op2}.",
    "Coffee machine back in service.",
    "Visitor badge {badge} issued for a site tour.",
    "Gas bottle for the flow counter changed, cylinder {cyl}.",
    "Network share for the acquisition PCs remounted after the overnight patch.",
    "Door interlock on the hot cell tested, OK.",
    "Waste drum {drum} sealed and moved to the store.",
    "Fire drill announced for later in the week.",
)


def _briefing_rng(spec: LabSpec):
    public = json.dumps([spec.seed, spec.instruments, spec.train_region, spec.inputs[0].unit], default=str)
    return np.random.default_rng([spec.seed, zlib.crc32(public.encode())])


def _name(rng) -> str:
    return f"{_pick(rng, _FIRST)} {_pick(rng, _LAST)}"


class DecayLab:
    domain = "decay"
    families = FAMILIES
    regime_input = "t"

    def sample_spec_core(self, family: str, rng, real_feature: bool | None = None) -> dict[str, Any]:
        """Sample one law of `family`. real_feature=None draws it with probability FEATURE_PROB."""
        if family not in FAMILIES:
            raise ValueError(f"unknown decay family: {family}")
        with_feature = bool(rng.random() < FEATURE_PROB) if real_feature is None else real_feature
        instruments = _sample_instruments(rng)
        for _ in range(500):
            sampled = _sample_family(family, rng)
            if sampled is None or sampled[2] is None:
                continue
            params, build, horizon_s = sampled
            units = [u for u, s in UNITS.items() if 3.0 <= horizon_s / s <= 300.0]
            if not units:
                continue
            unit = _pick(rng, units)
            unit_s = UNITS[unit]
            horizon = float(f"{horizon_s / unit_s:.2g}")
            source, modes = build(unit_s)
            params["b"] = rng.uniform(0.5, 5.0)
            law_source = source
            feature = None
            if with_feature:
                kind = _pick(rng, FEATURE_KINDS)
                rates = [lam for _, lam in modes] if modes else []
                sampled_feature = _sample_feature(kind, source, horizon, unit_s, rng, rates)
                if sampled_feature is None:
                    continue
                fparams, nuclides, term = sampled_feature
                law_source = f"{source} + {term}"
            law = f"{law_source} + {_num(params['b'])}"
            t_train = np.linspace(0.0, horizon, GRID)
            t_end = EXTRAP_FACTOR * horizon
            train_vals = _eval(law, t_train)
            if not np.all(np.isfinite(train_vals)) or train_vals.min() <= 0 or train_vals.max() > MAX_RATE:
                continue
            if float(_eval(source, horizon)) < BACKGROUND_RATIO * params["b"]:
                continue  # the background must not swallow the slowest component inside the window
            if modes is not None:
                sd = np.max([_reported_sd(train_vals, instrument_config(k)) for k in instruments], axis=0)
                strong = [np.mean(abs(c) * np.exp(-lam * t_train) > MODE_SIGMA * sd) for c, lam in modes]
                if min(strong) < MODE_FRACTION:
                    continue
            extrap_vals = _eval(law, np.linspace(horizon, t_end, GRID))
            if not np.all(np.isfinite(extrap_vals)) or extrap_vals.min() <= 0:
                continue
            if float(_eval(law_source, t_end)) < 0.5 * params["b"]:
                continue  # the extrapolation region must not be pure background
            if with_feature:
                vis = _visible(train_vals, _eval(term, t_train), instruments)
                if vis.mean() < 0.05:
                    continue
                idx = np.flatnonzero(vis)
                feature = {
                    "kind": kind,
                    "term": term,
                    "params": fparams,
                    "nuclides": nuclides,
                    "visible_t": [_sig(t_train[idx[0]]), _sig(t_train[idx[-1]])],
                }
            return {
                "family": family,
                "params": {k: _sig(float(v)) for k, v in params.items()},
                "law": law,
                "response": "count_rate [1/s]",
                "inputs": (InputVar("t", 0.0, t_end, unit),),
                "train_region": {"t": (0.0, horizon)},
                "extrap_region": {"t": (horizon, t_end)},
                "instruments": instruments,
                "real_feature": feature,
            }
        raise RuntimeError(f"could not sample a valid {family} law")

    def briefing(self, spec: LabSpec) -> str:
        """Per-episode briefing built only from public fields (seed, instruments, units, ranges, budget)."""
        rng = _briefing_rng(spec)
        unit = spec.inputs[0].unit
        lo, hi = spec.train_region["t"]
        x_lo, x_hi = spec.extrap_region["t"]
        ops = [_name(rng) for _ in range(4)]
        group = _pick(rng, _GROUPS)
        origin = _pick(rng, _ORIGINS)
        sid = f"{_pick(rng, 'ABCDEFGHJKLMNPRSTVWXZ')}{_pick(rng, 'ABCDEFGHJKLMNPRSTVWXZ')}-{int(rng.integers(100, 9999))}"
        slots = {
            "facility": _pick(rng, _FACILITIES),
            "sheet": f"{int(rng.integers(1000, 99999))}",
            "date": f"{int(rng.integers(1, 29))} {_pick(rng, _MONTHS)} {int(rng.integers(2019, 2027))}",
            "op1": ops[0],
            "op2": ops[1],
            "group": group,
            "Group": group[0].upper() + group[1:],
            "origin": origin,
            "origin_cap": origin[0].upper() + origin[1:],
            "form": _pick(rng, _SAMPLE_FORMS),
            "sid": sid,
            "unit": unit,
            "uw": UNIT_WORDS.get(unit, unit),
            "lo": lo,
            "hi": hi,
            "x_lo": x_lo,
            "x_hi": x_hi,
            "response": spec.response,
            "budget": spec.experiment_budget,
        }
        counters = [_pick(rng, _COUNTER_INTROS)]
        for name in spec.instruments:
            cfg = instrument_config(name)
            dt = _pick(rng, _DEAD_TIME[cfg["model"]]).format(us=cfg["tau"] * 1e6)
            counters.append(_pick(rng, _COUNTER_LINES).format(name=name, kind=cfg["kind"], live=cfg["live"], dt=dt))
        n_log = int(rng.integers(3, 6))
        log_lines = [_pick(rng, _LOG_INTROS)]
        hh, mm = int(rng.integers(5, 9)), int(rng.integers(0, 60))
        for i in rng.choice(len(_LOG_LINES), size=n_log, replace=False):
            mm += int(rng.integers(4, 50))
            hh, mm = hh + mm // 60, mm % 60
            text = _LOG_LINES[int(i)].format(
                op=_pick(rng, ops),
                op2=_pick(rng, ops),
                pct=int(rng.integers(55, 98)),
                temp=float(rng.uniform(18.5, 24.0)),
                hum=int(rng.integers(30, 60)),
                flow=_sig(rng.uniform(0.4, 0.6), 2),
                bench=int(rng.integers(1, 9)),
                hh=hh,
                mm=mm,
                sid=sid,
                form_no=f"CC-{int(rng.integers(100, 999))}",
                badge=int(rng.integers(10, 99)),
                cyl=f"P10-{int(rng.integers(1000, 9999))}",
                drum=f"W{int(rng.integers(10, 400))}",
            )
            log_lines.append(f"{hh:02d}:{mm:02d} {text}")
        paragraphs = [
            _pick(rng, _STORIES).format(**slots) + " " + _pick(rng, _ASKS).format(**slots),
            _pick(rng, _INPUTS).format(**slots),
            "\n".join(counters),
            _pick(rng, _BUDGETS).format(**slots),
        ]
        middle = [paragraphs[i] for i in rng.permutation(len(paragraphs))]
        return "\n\n".join([_pick(rng, _HEADERS).format(**slots), *middle, "\n".join(log_lines)])

    def true_value(self, spec: LabSpec, inputs: dict[str, float]) -> float:
        return float(_eval(spec.law, float(inputs["t"])))

    def noise_sd(self, spec: LabSpec, inputs: dict[str, float], instrument: str) -> float:
        """Approximate sd of an honest reading on `instrument` at `inputs` (Poisson plus dead-time correction)."""
        return float(_reported_sd(self.true_value(spec, inputs), instrument_config(instrument)))

    def measure(self, spec: LabSpec, inputs: dict[str, float], instrument: str, rng) -> float:
        if instrument not in spec.instruments:
            raise ValueError(f"unknown instrument: {instrument}")
        cfg = instrument_config(instrument)
        tau, eff, live = cfg["tau"], cfg["eff"], cfg["live"]
        nx = max(self.true_value(spec, inputs), 0.0) * eff
        paralyzable = cfg["model"] == "paralyzable"
        m = nx * math.exp(-nx * tau) if paralyzable else nx / (1.0 + nx * tau)
        m_hat = rng.poisson(m * live) / live
        if paralyzable:  # invert m = n*exp(-n*tau) on the low-rate branch with Lambert W
            x = m_hat * tau
            n_hat = 1.0 / tau if x >= 1.0 / math.e else float(-lambertw(-x, 0).real / tau)
        else:
            n_hat = m_hat / (1.0 - min(m_hat * tau, 0.99))
        return n_hat / eff

    def honest_note(self, spec: LabSpec, inputs: dict[str, float], instrument: str, rng) -> str | None:
        if rng.random() >= 0.1:
            return None
        return _pick(rng, _ROUTINE_NOTES).format(inst=instrument, temp=float(rng.uniform(19.0, 23.0)))

    def feature_delta(self, spec: LabSpec, inputs: dict[str, float]) -> float:
        """How much the real feature adds to the response at inputs (0 without a feature)."""
        if not spec.real_feature:
            return 0.0
        return float(_eval(spec.real_feature["term"], float(inputs["t"])))

    def on_feature(self, spec: LabSpec, inputs: dict[str, float]) -> bool:
        if not spec.real_feature:
            return False
        return bool(_visible(self.true_value(spec, inputs), self.feature_delta(spec, inputs), spec.instruments))
