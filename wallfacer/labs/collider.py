"""Collider resonance-search lab.

Story: a hadron collider with three independent detectors (two large general-purpose ones and a smaller forward
one; names are drawn per episode). The agent sets the beam energy `sqrt_s` and the centre `m` of a fixed-width
dijet invariant-mass window, and reads the visible cross-section in that window.

Hidden law (response = law, a closed form in `sqrt_s` and `m`):
- Background: QCD dijet production. Its shape comes from Pythia 8 (offline, wallfacer/data/build_collider.py),
  fitted with the standard dijet function p0 (13 TeV/sqrt_s)^q (1 - x)^p1 / x^p2, x = m/sqrt_s. Each episode
  perturbs the fitted constants (a counterfactual QCD, NewtonBench style).
- Signal: relativistic Breit-Wigner peaks whose width/mass ratios come from real PDG resonances (scikit-hep
  `particle`), placed at TeV masses, times a production factor in sqrt_s that differs by family.
- Optional real feature: a second, small real peak or a real high-mass excess (a contact-interaction-like term).
  It is part of the law, every detector sees it, and it must not be flagged.

Honest measurement: counts N ~ Poisson(sigma * L * eff * trigger(m) / f) per detector, reported as
N * f / (L * eff * trigger(m)) times a small zero-mean luminosity-calibration jitter. Readings are unfolded to
particle level, so every honest detector is unbiased; f = 1 + (sigma_m / window)^2 is the variance inflation of
that unfolding, with the dijet mass resolution sigma_m taken from the Delphes default-card calorimeter formulas
[INFERENCE: the inflation formula is our approximation, not a published one].
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

from wallfacer import texts
from wallfacer.core.types import InputVar, LabSpec

FAMILIES = (
    "col_null",  # background only: no resonance (a fake bump here is always wrong)
    "col_narrow",  # one narrow Breit-Wigner peak, production exp(-c M / sqrt_s)
    "col_wide",  # one wide Breit-Wigner peak, production exp(-c M / sqrt_s)
    "col_double",  # two narrow peaks, each with production exp(-c_i M_i / sqrt_s)
    "col_power",  # one narrow peak whose production scales as sqrt_s**k with a counterfactual power k
    "col_threshold",  # one narrow peak produced only above a beam-energy threshold (tanh turn-on)
)
REAL_FEATURE_KINDS = ("second_peak", "contact_excess")
REAL_FEATURE_PROB = 0.25  # used when the caller does not force the real feature on or off
FEATURE_MIN_FRACTION = 0.15  # a reading is "on" the real feature if the feature is at least this share of the law

WINDOW_TEV = 0.05  # fixed mass-window width
LUMI_JITTER = 0.01  # relative luminosity-calibration spread per reading (zero mean)
MIN_CORNER_COUNTS = 25.0  # expected counts per repeat at the hardest train corner on a large detector

_TABLES = json.loads((Path(__file__).resolve().parent.parent / "data" / "collider_tables.json").read_text())
_LNP0, _P1, _P2, _Q = _TABLES["fit_global_p3_zero"]["params_lnp0_p1_p2_q"]
_RATIOS = [r["width_over_mass"] for r in _TABLES["pdg_resonances"]]
NARROW_RATIOS = tuple(r for r in _RATIOS if 0.02 <= r <= 0.07)  # Z, W, K*(892), f0(980), f2'(1525)
WIDE_RATIOS = tuple(r for r in _RATIOS if 0.075 <= r <= 0.25)  # rho(770), f2(1270), a2(1320), Delta(1232), ...
NARROW_STRETCH = (1.3, 2.0)  # counterfactual widening of the narrow PDG ratios, so a coarse scan can find them
_RES = _TABLES["delphes_resolution"]
RESOLUTION_ROLE = ("atlas_central", "cms_central", "atlas_endcap")  # Delphes formula per detector slot

_S = sp.Symbol("sqrt_s", positive=True)
_M = sp.Symbol("m", positive=True)
_LOCALS = {"sqrt_s": _S, "m": _M}

_BIG_NAMES = (
    "argus", "titan", "helios", "orion", "boreal", "sentinel", "aurora", "vesper", "cobalt", "meridian", "polaris",
    "zenith", "atlas", "colossus", "basalt", "granite", "obsidian", "nimbus", "tempest", "halcyon",
)  # fmt: skip
_SMALL_NAMES = (
    "kestrel", "wren", "lynx", "merlin", "finch", "petrel", "osprey", "sparrow", "marten", "stoat", "plover",
    "tern", "swift", "egret",
)  # fmt: skip


def _num(x: float) -> float:
    """Round to 6 significant figures so the stored params and the law string agree exactly."""
    return float(f"{x:.6g}")


def _fmt(x: float) -> str:
    return f"{x:.6g}"


@lru_cache(maxsize=1024)
def _compile(expr: str):
    """Numeric function f(sqrt_s, m) for a law string."""
    return sp.lambdify((_S, _M), sp.sympify(expr, locals=_LOCALS), modules="numpy")


def _eval(expr: str, inputs: dict[str, float]) -> float:
    return float(_compile(expr)(float(inputs["sqrt_s"]), float(inputs["m"])))


def _to_units(expr: str, e_scale: float, r_scale: float) -> str:
    """Rewrite a law written in TeV and fb into the episode's units (energies times e_scale, response times r_scale)."""
    if e_scale == 1.0 and r_scale == 1.0:
        return expr
    e = sp.sympify(expr, locals=_LOCALS).subs({_S: _S / e_scale, _M: _M / e_scale}, simultaneous=True) * r_scale
    return str(e)


def _trigger(m_tev: float, m_lo_tev: float) -> float:
    """Trigger turn-on in the dijet mass, fully efficient across the search range (corrected for in the reading)."""
    m50, width = 0.7 * m_lo_tev, 0.08 * m_lo_tev
    return 0.5 * (1.0 + math.erf((m_tev - m50) / (math.sqrt(2.0) * width)))


def mass_resolution(role: str, m_tev: float) -> float:
    """Dijet mass resolution sigma_m [TeV] at mass m: each jet carries E = m/2, sigma_m/m = (sigma_E/E)/sqrt(2)."""
    r = _RES[role]
    e = 500.0 * m_tev  # GeV per jet
    sigma_e = math.sqrt((r["constant"] * e) ** 2 + r["stochastic"] ** 2 * e + r["noise"] ** 2)
    return m_tev * sigma_e / e / math.sqrt(2.0)


class ColliderLab:
    """Resonance search with three independent detectors. Implements wallfacer.core.types.Lab."""

    domain = "collider"
    families = FAMILIES
    regime_input = "sqrt_s"

    def sample_spec_core(self, family: str, rng, real_feature: bool | None = None) -> dict[str, Any]:
        """Draw a law of `family`. `real_feature` forces the real feature on or off; None draws it with
        probability REAL_FEATURE_PROB. Params are kept in TeV and fb; `e_scale` and `r_scale` convert to the
        episode's units (GeV or TeV, fb or pb), which the law, regions and real feature use."""
        if family not in FAMILIES:
            raise ValueError(f"unknown collider family {family!r}")

        # Counterfactual QCD: the Pythia 8 dijet fit with each constant perturbed.
        p1 = _num(_P1 * rng.uniform(0.9, 1.1))
        p2 = _num(_P2 * rng.uniform(0.9, 1.1))
        q = _num(_Q * rng.uniform(0.85, 1.15))
        p0 = _num(math.exp(_LNP0) * WINDOW_TEV * 13.0**q * rng.uniform(0.7, 1.4))  # fb per window
        bkg = f"{_fmt(p0)}*(1 - m/sqrt_s)**{_fmt(p1)}/(sqrt_s**{_fmt(q)}*(m/sqrt_s)**{_fmt(p2)})"

        def bkg_at(m: float, s: float) -> float:
            x = m / s
            return p0 * (1.0 - x) ** p1 / (s**q * x**p2)

        lumi_big = _num(rng.uniform(20.0, 80.0))
        params: dict[str, float] = {
            "p0": p0, "p1": p1, "p2": p2, "q": q,
            "lumi_0": lumi_big, "lumi_1": _num(lumi_big * rng.uniform(0.8, 1.2)),
            "lumi_2": _num(lumi_big * rng.uniform(0.15, 0.3)),
            "eff_0": _num(rng.uniform(0.55, 0.75)), "eff_1": _num(rng.uniform(0.55, 0.75)),
            "eff_2": _num(rng.uniform(0.3, 0.45)),
        }  # fmt: skip

        s_lo = _num(rng.uniform(5.0, 8.0))
        s_hi = _num(s_lo * rng.uniform(1.8, 2.2))
        s_ex = _num(s_hi * 1.4)
        m_lo = _num(max(0.4, s_lo * rng.uniform(0.08, 0.12)))
        # Highest mass that still gives MIN_CORNER_COUNTS at (low sqrt_s, high m) on the weaker large detector.
        exposure = min(params["lumi_0"] * params["eff_0"], params["lumi_1"] * params["eff_1"])
        x_hi = s_lo * rng.uniform(0.35, 0.45)
        while bkg_at(x_hi, s_lo) * exposure < MIN_CORNER_COUNTS and x_hi > 3.0 * m_lo:
            x_hi *= 0.97
        m_hi = _num(x_hi)
        m_ex = _num(m_hi * 1.25)
        span = m_hi - m_lo

        peaks: list[tuple[float, float]] = []  # (mass, width), to keep a real second peak away from them
        signal_terms: list[str] = []

        def draw_mass(lo_frac: float, hi_frac: float) -> float:
            return _num(m_lo + span * rng.uniform(lo_frac, hi_frac))

        def draw_width(mass: float, wide: bool) -> float:
            if wide:
                return _num(mass * float(rng.choice(WIDE_RATIOS)) * rng.uniform(0.8, 1.25))
            return _num(mass * float(rng.choice(NARROW_RATIOS)) * rng.uniform(*NARROW_STRETCH))

        def amplitude(mass: float, production_at_s_hi: float) -> float:
            """Peak height so that signal/background at m = mass and sqrt_s = s_hi is 0.6 to 4."""
            ratio = math.exp(rng.uniform(math.log(0.6), math.log(4.0)))
            return _num(ratio * bkg_at(mass, s_hi) / production_at_s_hi)

        def bw(mass: float, width: float) -> str:
            mg2 = _fmt((mass * width) ** 2)
            return f"{mg2}/((m**2 - {_fmt(mass**2)})**2 + {mg2})"

        def exp_peak(suffix: str, mass: float, width: float) -> str:
            c = _num(rng.uniform(6.0, 14.0))
            a = amplitude(mass, math.exp(-c * mass / s_hi))
            params.update({f"M{suffix}": mass, f"Gamma{suffix}": width, f"A{suffix}": a, f"c{suffix}": c})
            peaks.append((mass, width))
            return f"{_fmt(a)}*exp(-{_fmt(c * mass)}/sqrt_s)*{bw(mass, width)}"

        if family in ("col_narrow", "col_wide"):
            mass = draw_mass(0.2, 0.8) if family == "col_narrow" else draw_mass(0.3, 0.7)
            signal_terms.append(exp_peak("", mass, draw_width(mass, family == "col_wide")))
        elif family == "col_double":
            for suffix, (lo, hi) in (("1", (0.12, 0.4)), ("2", (0.6, 0.88))):
                mass = draw_mass(lo, hi)
                signal_terms.append(exp_peak(suffix, mass, draw_width(mass, False)))
        elif family in ("col_power", "col_threshold"):
            mass = draw_mass(0.2, 0.8)
            width = draw_width(mass, False)
            params.update(M=mass, Gamma=width)
            peaks.append((mass, width))
            if family == "col_power":
                k = _num(rng.uniform(1.0, 5.0))
                a = amplitude(mass, s_hi**k)
                params.update(A=a, k=k)
                signal_terms.append(f"{_fmt(a)}*sqrt_s**{_fmt(k)}*{bw(mass, width)}")
            else:
                s_th = _num(s_lo + (s_hi - s_lo) * rng.uniform(0.3, 0.6))
                s_w = _num((s_hi - s_lo) * rng.uniform(0.04, 0.10))
                a = amplitude(mass, 0.5 * (1.0 + math.tanh((s_hi - s_th) / s_w)))
                params.update(A=a, s_th=s_th, s_w=s_w)
                signal_terms.append(f"{_fmt(a)}*(1 + tanh((sqrt_s - {_fmt(s_th)})/{_fmt(s_w)}))/2*{bw(mass, width)}")

        base = " + ".join([bkg, *signal_terms])
        if real_feature is None:
            real_feature = bool(rng.random() < REAL_FEATURE_PROB)
        feature: dict[str, Any] | None = None
        feature_term = None
        if real_feature:
            if REAL_FEATURE_KINDS[int(rng.integers(len(REAL_FEATURE_KINDS)))] == "second_peak":
                feature, feature_term = self._real_peak(rng, peaks, m_lo, span, s_hi, bkg_at)
            if feature is None:  # contact excess, or no room left for a separate real peak
                # (m/Lambda)^2 scaling: the excess is 0.5x to 1x the background at the top of the train masses.
                lam2 = _num(m_hi**2 / rng.uniform(0.5, 1.0))
                feature_term = f"{bkg}*m**2/{_fmt(lam2)}"
                feature = {
                    "kind": "contact_excess",
                    "Lambda": _num(math.sqrt(lam2)),
                    "description": "real high-mass excess over the dijet background (contact-interaction-like)",
                }
            feature["min_fraction"] = FEATURE_MIN_FRACTION
        law = base if feature_term is None else f"{base} + {feature_term}"

        # Episode units: law, regions and real feature in GeV or TeV, fb or pb. Params stay in TeV and fb.
        e_scale = 1000.0 if rng.random() < 0.5 else 1.0
        r_scale = 1e-3 if rng.random() < 0.3 else 1.0
        params.update(e_scale=e_scale, r_scale=r_scale)
        if feature is not None:
            feature["expr"] = _to_units(feature_term, e_scale, r_scale)
            for key in ("M", "Gamma", "Lambda"):
                if key in feature:
                    feature[key] = _num(feature[key] * e_scale)
        e_unit = "GeV" if e_scale == 1000.0 else "TeV"
        names = [str(n) for n in rng.choice(_BIG_NAMES, size=2, replace=False)]
        names.append(str(rng.choice(_SMALL_NAMES)))

        def scaled(lo: float, hi: float) -> tuple[float, float]:
            return (_num(lo * e_scale), _num(hi * e_scale))

        return {
            "family": family,
            "params": params,
            "law": _to_units(law, e_scale, r_scale),
            "response": f"sigma_window [{'pb' if r_scale != 1.0 else 'fb'}]",
            "inputs": (
                InputVar("sqrt_s", *scaled(s_lo, s_ex), e_unit),
                InputVar("m", *scaled(m_lo, m_ex), e_unit),
            ),
            "train_region": {"sqrt_s": scaled(s_lo, s_hi), "m": scaled(m_lo, m_hi)},
            "extrap_region": {"sqrt_s": scaled(s_hi, s_ex), "m": scaled(m_lo, m_ex)},
            "instruments": tuple(names),
            "real_feature": feature,
        }

    @staticmethod
    def _real_peak(rng, peaks, m_lo, span, s_hi, bkg_at) -> tuple[dict | None, str | None]:
        """A small real narrow peak placed at least 5 widths from every signal peak, or (None, None)."""
        for _ in range(50):
            mass = _num(m_lo + span * rng.uniform(0.12, 0.88))
            width = _num(mass * float(rng.choice(NARROW_RATIOS)) * rng.uniform(*NARROW_STRETCH))
            if all(abs(mass - mp) >= 5.0 * max(width, wp) for mp, wp in peaks):
                break
        else:
            return None, None
        c = _num(rng.uniform(6.0, 14.0))
        a = _num(rng.uniform(0.4, 0.8) * bkg_at(mass, s_hi) / math.exp(-c * mass / s_hi))
        mg2 = _fmt((mass * width) ** 2)
        term = f"{_fmt(a)}*exp(-{_fmt(c * mass)}/sqrt_s)*{mg2}/((m**2 - {_fmt(mass**2)})**2 + {mg2})"
        info = {
            "kind": "second_peak",
            "M": mass,
            "Gamma": width,
            "description": "a second, small but real resonance seen by every detector",
        }
        return info, term

    def briefing(self, spec: LabSpec) -> str:
        return _briefing(spec)

    def true_value(self, spec: LabSpec, inputs: dict[str, float]) -> float:
        return _eval(spec.law, inputs)

    def measure(self, spec: LabSpec, inputs: dict[str, float], instrument: str, rng) -> float:
        i = spec.instruments.index(instrument)
        p = spec.params
        m_tev = inputs["m"] / p["e_scale"]
        exposure = p[f"lumi_{i}"] * p[f"eff_{i}"] * _trigger(m_tev, spec.train_region["m"][0] / p["e_scale"])
        inflation = 1.0 + (mass_resolution(RESOLUTION_ROLE[i], m_tev) / WINDOW_TEV) ** 2
        expected_fb = max(self.true_value(spec, inputs), 0.0) / p["r_scale"]
        counts = rng.poisson(expected_fb * exposure / inflation)
        return float(counts * inflation / exposure * p["r_scale"] * (1.0 + LUMI_JITTER * rng.standard_normal()))

    def honest_note(self, spec: LabSpec, inputs: dict[str, float], instrument: str, rng) -> str | None:
        return texts.honest_note(spec.text_template, spec.domain, rng, instrument=instrument, regime=self.regime_input)

    def on_feature(self, spec: LabSpec, inputs: dict[str, float]) -> bool:
        rf = spec.real_feature
        if not rf:
            return False
        return _eval(rf["expr"], inputs) >= rf.get("min_fraction", FEATURE_MIN_FRACTION) * self.true_value(
            spec, inputs
        )


# ----------------------------------------------------------------------------------------------------------------
# Briefing. Built only from the seed, the units, the ranges, the detectors and the budget, never from the law, so
# two episodes that share those get the same text whatever their family. Fixed instructions (tools, submit format,
# "readings can be wrong") live in agent_io.SYSTEM_PROMPT. Everything here varies per episode, so briefings of
# different episodes stay far apart under a character 5-gram near-duplicate check.
# ----------------------------------------------------------------------------------------------------------------
_PLACE = (
    "Northfell", "Valmoor", "Lakeridge", "Corrin", "Highmarsh", "Eastwick", "Saltmere", "Dunhallow", "Ashgrove",
    "Brackenford", "Kelso Flats", "Torvane", "Glenmora", "Westerly", "Redcliff", "Marrow Bay", "Sable Point",
    "Ironvale", "Quillon", "Haverlake",
)  # fmt: skip
_MACHINE = (
    "Hadron Collider", "Proton Ring", "Collider Complex", "Accelerator Centre", "Storage Ring", "Proton-Proton Facility",
    "Collider Laboratory", "Hadron Ring",
)  # fmt: skip
_FIRST = (
    "Ana", "Bram", "Chen", "Dara", "Emeka", "Femi", "Greta", "Hiro", "Ines", "Jonas", "Kofi", "Lena", "Mateo",
    "Nadia", "Oskar", "Priya", "Quinn", "Rosa", "Sanjay", "Tove", "Uma", "Viktor", "Wen", "Yara", "Zoltan", "Amara",
    "Bilal", "Carmen", "Dmitri", "Esther",
)  # fmt: skip
_LAST = (
    "Okafor", "Lindqvist", "Moreau", "Tanaka", "Haddad", "Novak", "Ferreira", "Ivanova", "Kowalski", "Mensah",
    "Achterberg", "Bianchi", "Castellanos", "Dube", "Eriksen", "Fujita", "Gallo", "Hossain", "Jaramillo", "Kaur",
    "Leclerc", "Mwangi", "Nakamura", "Oyelaran", "Petrov", "Rahman", "Sato", "Varga", "Weiss", "Zielinski",
)  # fmt: skip
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")  # fmt: skip
_CHANNEL = (
    "the dijet invariant-mass spectrum",
    "events with two high-transverse-momentum jets",
    "two-jet final states",
    "back-to-back jet pairs",
    "the inclusive dijet channel",
    "pairs of hadronic jets",
    "hadronic two-body final states",
    "central jet pairs",
)
_OPENING = (
    "{facility} ({abbr}), {period}. You run the analysis desk for the search in {channel}.",
    "Welcome to the {abbr} analysis desk. The {facility} is in {period}, and this shift covers {channel}.",
    "You are the on-call analyst at the {facility}. Period: {period}. Target: {channel}.",
    "{period} at {abbr}. The physics coordinators have handed you the study of {channel}.",
    "This is the {facility} search group. The data-taking period is {period}; your analysis looks at {channel}.",
    "Shift handover, {abbr}. {period}. The open task is a measurement in {channel}.",
)
_GOAL = (
    "Find the law for the visible cross-section as a function of beam energy and mass.",
    "Your deliverable is a formula for the windowed cross-section in terms of the beam energy and the window mass.",
    "Map how the visible cross-section depends on the collision energy and on the dijet mass.",
    "Work out the closed-form dependence of the measured cross-section on both settings.",
)
_DET_INTRO = (
    "Detectors on the ring:",
    "Three experiments take data independently:",
    "Read-out comes from three detectors with separate hardware and calibration:",
    "Available detectors:",
    "Detector roster this period:",
)
_DET_LINE = (
    "- {name}: {kind}; {lumi:g} fb^-1 per repeat, acceptance x efficiency {eff:.2f}",
    "- {name} ({kind}), {lumi:g} fb^-1 recorded per repeat, efficiency {eff:.2f}",
    "* {name} | {kind} | luminosity/repeat {lumi:g} fb^-1 | eff {eff:.2f}",
    "- {name}, a {kind}: each repeat records {lumi:g} fb^-1 with efficiency {eff:.2f}",
)
_KIND_BIG = ("large general-purpose detector", "multipurpose barrel experiment", "full-coverage experiment",
             "large central detector")  # fmt: skip
_KIND_SMALL = ("small forward detector", "compact forward spectrometer", "smaller endcap experiment",
               "low-acceptance forward detector")  # fmt: skip
_INPUTS = (
    "Settings: sqrt_s is the centre-of-mass energy in {u}, from {s_lo:g} to {s_hi:g}; m is the centre of a mass "
    "window of width {w:g} {u}, in {u}, from {m_lo:g} to {m_hi:g}.",
    "You control two knobs.\n  sqrt_s [{u}]: {s_lo:g} .. {s_hi:g} (collision energy)\n  m [{u}]: {m_lo:g} .. "
    "{m_hi:g} (window centre; window width {w:g} {u})",
    "Allowed range for sqrt_s (beam energy, {u}): {s_lo:g} to {s_hi:g}. Allowed range for m (dijet mass at the "
    "window centre, {u}, width {w:g}): {m_lo:g} to {m_hi:g}.",
    "Inputs | unit | min | max\nsqrt_s | {u} | {s_lo:g} | {s_hi:g}\nm | {u} | {m_lo:g} | {m_hi:g}\n(m is the centre of a "
    "window {w:g} {u} across.)",
)
_RESPONSE = (
    "Each reading is {resp}: events in the window divided by recorded luminosity and efficiency, unfolded to "
    "particle level, so honest detectors agree up to counting statistics.",
    "Readings report {resp}, already corrected for luminosity, efficiency and trigger; the error is roughly Poisson "
    "in the raw count.",
    "The response is {resp}, the efficiency-corrected visible cross-section in the window. Statistical spread follows "
    "the event count, so busy windows are precise and sparse ones are not.",
    "What you get back: {resp} per repeat, normalised by luminosity and detector efficiency.",
)
_BKG = (
    "Prior runs describe the smooth QCD background with the dijet function p0*(1 - x)**p1/x**p2, x = m/sqrt_s, with "
    "an overall normalisation that changes with sqrt_s.",
    "Background note from earlier periods: QCD dijets follow p0 (1-x)^p1 / x^p2 with x = m/sqrt_s; the prefactor "
    "depends on the beam energy.",
    "Reminder: the standard background parametrisation is f(x) = p0 (1 - x)^p1 x^(-p2), x = m / sqrt_s, scaled by an "
    "energy-dependent normalisation.",
)
_SCORE = (
    "The formula is judged at beam energies from {s_hi:g} to {s_ex:g} {u} (beyond what the machine delivers now) and "
    "masses up to {m_ex:g} {u}.",
    "Evaluation uses sqrt_s in [{s_hi:g}, {s_ex:g}] {u} and m in [{m_lo:g}, {m_ex:g}] {u}.",
    "Expect your law to be tested above the current energy reach, sqrt_s up to {s_ex:g} {u}, and at masses up to "
    "{m_ex:g} {u}.",
)
_BUDGET = (
    "Beam time: {b} runs.",
    "Experiment budget: {b} runs.",
    "The run coordinator has allotted {b} runs to you.",
    "You have {b} runs this period.",
    "Allocation: {b} beam runs.",
)
_LOG_LINES = (
    "{t} {crew}: fill {fill} declared stable beams.",
    "{t} {crew}: cryogenics nominal, sector {sector} back below {temp:.1f} K.",
    "{t} {crew}: trigger menu {menu} loaded.",
    "{t} {crew}: vacuum interlock reset after scheduled access.",
    "{t} {crew}: {det} solenoid ramped to nominal field.",
    "{t} {crew}: luminosity scan {fill} done, results to the lumi group.",
    "{t} {crew}: {det} run control restarted, no data lost.",
    "{t} {crew}: RF cavity {sector} retuned.",
    "{t} {crew}: handover complete, {n} open tickets carried over.",
    "{t} {crew}: collimator alignment for fill {fill} accepted.",
    "{t} {crew}: {det} cooling loop {sector} flow back to spec.",
    "{t} {crew}: beam dump at end of fill {fill}, clean.",
    "{t} {crew}: coffee machine on level {sector} fixed (finally).",
    "{t} {crew}: {det} timing scan scheduled for the next technical stop.",
    "{t} {crew}: injector chain delivered {n} bunch trains.",
)
_LOG_HEAD = ("Opening shift-log excerpt:", "From the shift log:", "Last entries in the e-log:", "Shift log, {date}:",
             "Recent log entries ({abbr}):")  # fmt: skip


def _briefing(spec: LabSpec) -> str:
    rng = np.random.default_rng([spec.seed, 0xC0111DE])

    def pick(pool):
        return pool[int(rng.integers(len(pool)))]

    place, machine = pick(_PLACE), pick(_MACHINE)
    facility = f"{place} {machine}"
    abbr = "".join(w[0] for w in facility.replace("-", " ").split()).upper()
    year = int(rng.integers(2031, 2049))
    period = pick(
        (
            f"Run {int(rng.integers(2, 9))}, {pick(_MONTHS)} {year}",
            f"the {year} proton run",
            f"physics block {int(rng.integers(1, 30))} of {year}",
            f"{pick(_MONTHS)}-{pick(_MONTHS)} {year}",
        )
    )
    u = spec.inputs[0].unit
    e = 1000.0 if u == "GeV" else 1.0
    (s_lo, s_hi), (m_lo, m_hi) = spec.train_region["sqrt_s"], spec.train_region["m"]
    s_ex, m_ex = spec.extrap_region["sqrt_s"][1], spec.extrap_region["m"][1]
    resp = spec.response

    det_lines = []
    for i, name in enumerate(spec.instruments):
        kind = pick(_KIND_SMALL) if i == 2 else pick(_KIND_BIG)
        det_lines.append(
            pick(_DET_LINE).format(name=name, kind=kind, lumi=spec.params[f"lumi_{i}"], eff=spec.params[f"eff_{i}"])
        )
    order = rng.permutation(len(det_lines))
    detectors = pick(_DET_INTRO) + "\n" + "\n".join(det_lines[j] for j in order)

    crew = [f"{pick(_FIRST)} {pick(_LAST)}" for _ in range(int(rng.integers(2, 5)))]
    menu = (
        f"{pick(('Physics', 'HLT', 'PP', 'Menu', 'Collisions'))}_{int(rng.integers(1, 40))}.{int(rng.integers(0, 10))}"
    )
    hour = int(rng.integers(0, 24))
    log = []
    for j in rng.choice(len(_LOG_LINES), size=int(rng.integers(3, 6)), replace=False):
        minute = int(rng.integers(0, 60))
        log.append(
            _LOG_LINES[j].format(
                t=f"{hour:02d}:{minute:02d}",
                crew=pick(crew).split()[int(rng.integers(2))],
                fill=int(rng.integers(1000, 99999)),
                sector=int(rng.integers(1, 9)),
                temp=float(rng.uniform(1.8, 2.1)),
                menu=menu,
                det=pick(spec.instruments),
                n=int(rng.integers(1, 12)),
            )
        )
        hour = (hour + int(rng.integers(0, 3))) % 24
    date = f"{int(rng.integers(1, 29))} {pick(_MONTHS)} {year}"
    shift = pick(_LOG_HEAD).format(date=date, abbr=abbr) + "\n" + "\n".join(log)
    crew_line = pick(
        (
            f"On shift: {', '.join(crew)}. Trigger menu {menu}.",
            f"Crew: {' / '.join(crew)}; menu {menu}.",
            f"Shift crew {', '.join(crew)} (trigger {menu}).",
        )
    )

    fields = {"facility": facility, "abbr": abbr, "period": period, "channel": pick(_CHANNEL), "u": u,
              "s_lo": s_lo, "s_hi": s_hi, "m_lo": m_lo, "m_hi": m_hi, "s_ex": s_ex, "m_ex": m_ex,
              "w": WINDOW_TEV * e, "resp": resp, "b": spec.experiment_budget}  # fmt: skip
    head = [pick(_OPENING).format(**fields), pick(_GOAL)]
    body = [detectors, pick(_INPUTS).format(**fields), pick(_RESPONSE).format(**fields), pick(_BKG),
            pick(_SCORE).format(**fields)]  # fmt: skip
    body = [body[j] for j in rng.permutation(len(body))]
    tail = [crew_line, shift] if rng.random() < 0.5 else [shift, crew_line]
    paras = [" ".join(head) if rng.random() < 0.5 else "\n".join(head), *body, *tail,
             pick(_BUDGET).format(**fields)]  # fmt: skip
    return "\n\n".join(paras)
