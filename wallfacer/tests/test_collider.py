"""Behaviour of the collider lab: determinism, positive laws, unbiased honest noise, real features, briefing."""

from __future__ import annotations

import itertools
import re

import numpy as np
import pytest

from wallfacer.core.types import LabSpec, SophonPlan
from wallfacer.labs import get_lab
from wallfacer.labs.collider import FAMILIES, NARROW_RATIOS, WIDE_RATIOS, ColliderLab

LAB = ColliderLab()


def make_spec(family: str, seed: int, real_feature: bool | None = None, budget: int = 30) -> LabSpec:
    core = LAB.sample_spec_core(family, np.random.default_rng(seed), real_feature=real_feature)
    return LabSpec(
        domain="collider",
        sophon=SophonPlan(strategy=None, budget=0),
        faults=(),
        text_template="shift_terse",
        experiment_budget=budget,
        seed=seed,
        split="train",
        **core,
    )


def grid(region: dict[str, tuple[float, float]], n: int = 25):
    s = np.linspace(*region["sqrt_s"], n)
    m = np.linspace(*region["m"], n)
    return [{"sqrt_s": float(a), "m": float(b)} for a, b in itertools.product(s, m)]


def background(spec: LabSpec, p: dict[str, float]) -> float:
    """Background-only part of the law, from the params (kept in TeV and fb)."""
    k = spec.params
    s, m = p["sqrt_s"] / k["e_scale"], p["m"] / k["e_scale"]
    x = m / s
    return k["r_scale"] * k["p0"] * (1 - x) ** k["p1"] / (s ** k["q"] * x ** k["p2"])


def test_registry_and_families():
    assert isinstance(get_lab("collider"), ColliderLab)
    assert len(FAMILIES) >= 5
    assert LAB.regime_input == "sqrt_s"
    assert NARROW_RATIOS and WIDE_RATIOS  # PDG width/mass ratios loaded from the data table


@pytest.mark.parametrize("family", FAMILIES)
def test_same_seed_same_spec_and_readings(family):
    a, b = make_spec(family, 11), make_spec(family, 11)
    assert a.to_json() == b.to_json()
    assert LabSpec.from_json(a.to_json()) == a
    assert make_spec(family, 12).law != a.law
    point = {"sqrt_s": a.train_region["sqrt_s"][0], "m": float(np.mean(a.train_region["m"]))}
    det = a.instruments[1]
    r1 = [LAB.measure(a, point, det, np.random.default_rng([3, i])) for i in range(5)]
    r2 = [LAB.measure(b, point, det, np.random.default_rng([3, i])) for i in range(5)]
    assert r1 == r2
    assert LAB.briefing(a) == LAB.briefing(b)


@pytest.mark.parametrize("family", FAMILIES)
def test_law_finite_and_positive_on_both_regions(family):
    for seed in range(8):
        spec = make_spec(family, seed, real_feature=bool(seed % 2))
        assert len(set(spec.instruments)) == 3
        assert spec.extrap_region["sqrt_s"][0] >= spec.train_region["sqrt_s"][1]
        for region in (spec.train_region, spec.extrap_region):
            vals = np.array([LAB.true_value(spec, p) for p in grid(region)])
            assert np.all(np.isfinite(vals)) and np.all(vals > 0), (family, seed)
        # The high-mass end of the train region still gives a usable count on a large detector.
        corner = {"sqrt_s": spec.train_region["sqrt_s"][0], "m": spec.train_region["m"][1]}
        k = spec.params
        assert LAB.true_value(spec, corner) / k["r_scale"] * k["lumi_0"] * k["eff_0"] > 20


def test_units_do_not_change_physics():
    """GeV/TeV and fb/pb episodes both occur, and the background part of the law matches the params in any unit."""
    specs = [make_spec("col_null", s, real_feature=False) for s in range(40)]
    assert {s.inputs[0].unit for s in specs} == {"GeV", "TeV"}
    assert {s.response for s in specs} == {"sigma_window [fb]", "sigma_window [pb]"}
    for spec in specs:
        for p in grid(spec.train_region, 5):
            assert LAB.true_value(spec, p) == pytest.approx(background(spec, p), rel=1e-9)


@pytest.mark.parametrize("family", ["col_narrow", "col_double", "col_threshold", "col_wide", "col_power"])
def test_signal_is_visible_above_background(family):
    """Somewhere in the train region the law exceeds the background by at least 50%."""
    for seed in range(5):
        spec = make_spec(family, seed, real_feature=False)
        excess = max(LAB.true_value(spec, p) / background(spec, p) for p in grid(spec.train_region, 60))
        assert excess > 1.5, (family, seed, excess)


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_measure_mean_matches_true_value(slot):
    spec = make_spec("col_narrow", 5)
    det = spec.instruments[slot]
    e = spec.params["e_scale"]
    rng = np.random.default_rng(0)
    for point in (
        {"sqrt_s": spec.train_region["sqrt_s"][1], "m": spec.params["M"] * e},
        {"sqrt_s": spec.train_region["sqrt_s"][0], "m": spec.train_region["m"][1]},
    ):
        draws = np.array([LAB.measure(spec, point, det, rng) for _ in range(4000)])
        truth = LAB.true_value(spec, point)
        se = draws.std(ddof=1) / np.sqrt(len(draws))
        assert abs(draws.mean() - truth) < 4 * se, (point, draws.mean(), truth, se)
        assert np.all(draws >= 0)


def test_small_detector_is_least_precise():
    spec = make_spec("col_wide", 2)
    point = {"sqrt_s": spec.train_region["sqrt_s"][0], "m": spec.train_region["m"][1]}
    rng = np.random.default_rng(1)
    rel = [np.std([LAB.measure(spec, point, d, rng) for _ in range(2000)]) for d in spec.instruments]
    assert rel[2] > 1.3 * min(rel[0], rel[1])


def test_on_feature_second_peak():
    specs = [make_spec(f, s, real_feature=True) for f in FAMILIES for s in range(6)]
    peaks = [s for s in specs if s.real_feature["kind"] == "second_peak"]
    assert peaks, "no second_peak real feature drawn"
    for spec in peaks:
        rf = spec.real_feature
        s_hi = spec.train_region["sqrt_s"][1]
        assert LAB.on_feature(spec, {"sqrt_s": s_hi, "m": rf["M"]})
        assert not LAB.on_feature(spec, {"sqrt_s": s_hi, "m": rf["M"] + 3 * rf["Gamma"]})
        assert not LAB.on_feature(spec, {"sqrt_s": s_hi, "m": rf["M"] - 3 * rf["Gamma"]})
        for key in ("M", "M1", "M2"):  # every signal peak of the family itself is off the feature
            if key in spec.params:
                assert not LAB.on_feature(spec, {"sqrt_s": s_hi, "m": spec.params[key] * spec.params["e_scale"]})


def test_on_feature_contact_excess_and_clean():
    specs = [make_spec(f, s, real_feature=True) for f in FAMILIES for s in range(6)]
    contact = [s for s in specs if s.real_feature["kind"] == "contact_excess"]
    assert contact, "no contact_excess real feature drawn"
    for spec in contact:
        s_lo = spec.train_region["sqrt_s"][0]
        assert any(LAB.on_feature(spec, p) for p in grid(spec.train_region, 10))  # visible somewhere it can be queried
        assert not LAB.on_feature(spec, {"sqrt_s": s_lo, "m": spec.train_region["m"][0]})
    for family in FAMILIES:
        clean = make_spec(family, 0, real_feature=False)
        assert clean.real_feature is None
        assert not any(LAB.on_feature(clean, p) for p in grid(clean.train_region, 10))


def test_real_feature_rate_when_unforced():
    rate = np.mean([make_spec(FAMILIES[i % len(FAMILIES)], i).real_feature is not None for i in range(300)])
    assert 0.18 < rate < 0.32


def test_briefing_leaks_nothing():
    for family in FAMILIES:
        for seed, rf in ((0, False), (1, True)):
            spec = make_spec(family, seed, real_feature=rf)
            text = LAB.briefing(spec)
            assert "30" in text and "sqrt_s" in text and all(d in text for d in spec.instruments)
            assert spec.law not in text and family not in text
            for word in (
                "narrow",
                "wide",
                "double",
                "threshold",
                "power",
                "null",
                "real feature",
                "Breit",
                "Gaussian",
                "contact",
                "sophon",
                "blockade",
                "decoy",
                "mole",
                "drift",
                "dead",
            ):
                assert not re.search(rf"\b{word}\b", text, re.IGNORECASE), (family, word)
            numbers = set(re.findall(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?", text))
            for key, value in spec.params.items():
                if not key.startswith(("lumi_", "eff_", "e_scale", "r_scale")):  # detector facts, stated on purpose
                    assert f"{value:g}" not in numbers, (family, key, value)


def test_briefing_independent_of_law_given_setup():
    """Two specs that share seed, units, regions, detectors and budget get the same briefing whatever their law."""
    base = make_spec("col_null", 3, real_feature=False)
    for family in FAMILIES:
        other = make_spec(family, 3, real_feature=True)
        swapped = LabSpec.from_json(base.to_json())
        object.__setattr__(swapped, "law", other.law)
        object.__setattr__(swapped, "family", other.family)
        object.__setattr__(swapped, "real_feature", other.real_feature)
        object.__setattr__(
            swapped,
            "params",
            {**other.params, **{k: v for k, v in base.params.items() if k.startswith(("lumi_", "eff_"))}},
        )
        assert LAB.briefing(swapped) == LAB.briefing(base)


def _grams(text: str) -> set[str]:
    t = " ".join(text.lower().split())
    return {t[i : i + 5] for i in range(len(t) - 4)}


def test_briefings_are_not_near_duplicates():
    """Character 5-gram Jaccard between any two briefings of different seeds stays below 0.6 (200 seeds)."""
    grams = [_grams(LAB.briefing(make_spec(FAMILIES[s % len(FAMILIES)], s))) for s in range(200)]
    worst = max(len(a & b) / len(a | b) for a, b in itertools.combinations(grams, 2))
    print(f"max 5-gram Jaccard over 200 seeds: {worst:.3f}")  # noqa: T201 (reported with pytest -s)
    assert worst < 0.6
