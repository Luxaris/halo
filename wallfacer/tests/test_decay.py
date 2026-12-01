"""Behaviour tests for the radiochemistry decay lab."""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest
import sympy as sp
from scipy.optimize import curve_fit

from wallfacer.baseline import oracle_recovers
from wallfacer.core.types import LabSpec, SophonPlan
from wallfacer.labs import get_lab
from wallfacer.labs.decay import FAMILIES, DecayLab, bateman_activities, instrument_config, nuclear_data
from wallfacer.texts import TEMPLATES

LAB = DecayLab()


def make_spec(core: dict, seed: int = 0, budget: int = 20) -> LabSpec:
    return LabSpec(
        domain="decay",
        sophon=SophonPlan(None, 0),
        faults=(),
        text_template=next(iter(TEMPLATES)),
        experiment_budget=budget,
        seed=seed,
        split="train",
        **core,
    )


def law_on(spec: LabSpec, t: np.ndarray) -> np.ndarray:
    return np.array([LAB.true_value(spec, {"t": float(x)}) for x in t])


def log_score(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.clip(1 - np.abs(np.log(pred / true)) / np.log(2), 0, 1)))


def char5(text: str) -> set[str]:
    s = " ".join(text.lower().split())
    return {s[i : i + 5] for i in range(len(s) - 4)}


def test_registry_and_family_count():
    assert isinstance(get_lab("decay"), DecayLab)
    assert len(LAB.families) >= 5 and len(set(LAB.families)) == len(LAB.families)
    assert LAB.regime_input == "t"


def test_bateman_matches_radioactivedecay_reference():
    """The runtime closed form reproduces activities that radioactivedecay (ICRP-107) computed offline."""
    refs = nuclear_data()["reference"]
    assert refs
    for ref in refs:
        got = bateman_activities(ref["half_lives_s"], ref["fractions"], ref["times_s"])
        for k, member in enumerate(ref["members"]):
            want = np.asarray(ref["activity_bq"][member])
            np.testing.assert_allclose(got[k], want, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("family", FAMILIES)
def test_sampling_is_deterministic_per_seed(family):
    a = LAB.sample_spec_core(family, np.random.default_rng(11))
    b = LAB.sample_spec_core(family, np.random.default_rng(11))
    c = LAB.sample_spec_core(family, np.random.default_rng(12))
    assert a == b
    assert a["law"] != c["law"]
    spec = make_spec(a)
    assert LabSpec.from_json(spec.to_json()) == spec


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("feature", [False, True])
def test_law_is_finite_positive_sympy_in_t(family, feature):
    for seed in range(5):
        spec = make_spec(LAB.sample_spec_core(family, np.random.default_rng(seed), real_feature=feature))
        assert spec.family == family and (spec.real_feature is not None) == feature
        assert sp.sympify(spec.law).free_symbols == {sp.Symbol("t")}
        (lo, hi), (xlo, xhi) = spec.train_region["t"], spec.extrap_region["t"]
        assert hi <= xlo < xhi  # extrapolation lies at later times than any allowed query
        for a, b in ((lo, hi), (xlo, xhi)):
            vals = law_on(spec, np.linspace(a, b, 64))
            assert np.all(np.isfinite(vals)) and np.all(vals > 0)


def test_real_families_use_real_half_lives():
    data = nuclear_data()
    for seed in range(5):
        p = LAB.sample_spec_core("decay_single", np.random.default_rng(seed))["params"]
        real = data["chains"]["single"][int(p["chain_index"])]["half_lives_s"][0]
        assert p["T1_s"] == pytest.approx(real, rel=1e-4)
        q = LAB.sample_spec_core("decay_shifted", np.random.default_rng(seed))["params"]
        assert all(abs(np.log(q[k])) >= 0.3 - 1e-6 for k in q if k.startswith("shift_"))


@pytest.mark.parametrize("family", ["decay_single", "decay_chain", "decay_two", "decay_branch", "decay_shifted"])
def test_every_component_decays_visibly_inside_the_window(family):
    """Each exponential decays within the window (no slow term trading off against background) and none is gone
    too early; the source stays well above background at the end; extrapolation runs to twice the window."""
    t = sp.Symbol("t")
    for seed in range(8):
        core = LAB.sample_spec_core(family, np.random.default_rng(seed), real_feature=False)
        horizon = core["train_region"]["t"][1]
        assert core["extrap_region"]["t"] == pytest.approx((horizon, 2 * horizon))
        law = sp.sympify(core["law"])
        rates = [float(-e.args[0].coeff(t)) for e in law.atoms(sp.exp)]
        assert rates
        half_lives = np.log(2) / np.array(rates)
        assert half_lives.max() <= 0.7 * horizon * 1.05
        assert half_lives.min() >= 0.04 * horizon * 0.95
        source_end = float((law - core["params"]["b"]).subs(t, horizon))
        assert source_end >= 2 * core["params"]["b"] * 0.99


@pytest.mark.parametrize("family", FAMILIES)
def test_template_oracle_recovers_clean_laws(family):
    """Identifiability: a fit that knows the law's form recovers it from a dense design for most clean specs."""
    ok = [
        oracle_recovers(make_spec(LAB.sample_spec_core(family, np.random.default_rng(seed), real_feature=False), seed))
        for seed in range(10)
    ]
    assert sum(ok) >= 8, ok


def test_real_feature_fraction_near_quarter():
    rng = np.random.default_rng(5)
    n = 210
    hits = sum(LAB.sample_spec_core(FAMILIES[i % len(FAMILIES)], rng)["real_feature"] is not None for i in range(n))
    assert 0.18 <= hits / n <= 0.32


@pytest.mark.parametrize("family", FAMILIES)
def test_measure_mean_matches_true_value(family):
    spec = make_spec(LAB.sample_spec_core(family, np.random.default_rng(3)))
    hi = spec.train_region["t"][1]
    rng = np.random.default_rng(99)
    n = 3000
    sds = {}
    for t in (0.0, 0.3 * hi, hi):  # t=0 is the hot end where the dead-time correction matters most
        truth = LAB.true_value(spec, {"t": t})
        for inst in spec.instruments:
            draws = np.array([LAB.measure(spec, {"t": t}, inst, rng) for _ in range(n)])
            sd = LAB.noise_sd(spec, {"t": t}, inst)
            assert abs(draws.mean() - truth) < 4 * sd / np.sqrt(n) + 2e-3 * truth
            assert draws.std() == pytest.approx(sd, rel=0.15)
            sds[inst] = sd
    assert len({round(v, 9) for v in sds.values()}) == 3  # distinct honest noise per counter


def test_instruments_mix_dead_time_models_and_vary():
    names = [LAB.sample_spec_core("decay_two", np.random.default_rng(s))["instruments"] for s in range(30)]
    for inst in names:
        models = {instrument_config(n)["model"] for n in inst}
        assert len(inst) == 3 and models == {"paralyzable", "nonparalyzable"}
    assert len(set(names)) == len(names)
    spec = make_spec(LAB.sample_spec_core("decay_two", np.random.default_rng(1)))
    with pytest.raises(ValueError):
        LAB.measure(spec, {"t": 0.0}, "Z-1", np.random.default_rng(0))


@pytest.mark.parametrize("family", FAMILIES)
def test_on_feature_only_where_feature_beats_noise(family):
    seen = 0
    for seed in range(4):
        spec = make_spec(LAB.sample_spec_core(family, np.random.default_rng(seed), real_feature=True))
        ts = np.linspace(*spec.train_region["t"], 200)
        flags = np.array([LAB.on_feature(spec, {"t": float(t)}) for t in ts])
        for t, flag in zip(ts, flags, strict=True):
            delta = abs(LAB.feature_delta(spec, {"t": float(t)}))
            worst = max(LAB.noise_sd(spec, {"t": float(t)}, i) for i in spec.instruments)
            if flag:
                assert delta > worst
            elif delta > 3 * worst:
                pytest.fail("feature far above noise but not marked")
        seen += flags.sum()
        if spec.real_feature["kind"] == "short_component":
            assert not LAB.on_feature(spec, {"t": spec.train_region["t"][1]})
        clean = make_spec(LAB.sample_spec_core(family, np.random.default_rng(seed), real_feature=False))
        assert not any(LAB.on_feature(clean, {"t": float(t)}) for t in ts)
    assert seen > 0


def test_both_feature_kinds_occur():
    rng = np.random.default_rng(2)
    kinds = {LAB.sample_spec_core(f, rng, real_feature=True)["real_feature"]["kind"] for f in FAMILIES * 3}
    assert kinds == {"short_component", "ingrowth_bump"}


@pytest.mark.parametrize("family", [f for f in FAMILIES if f != "decay_single"])
def test_early_single_exponential_fit_fails_to_extrapolate(family):
    """A one-isotope fit on the train region misses the later times unless the form is right."""
    fails = 0
    for seed in range(10):
        spec = make_spec(LAB.sample_spec_core(family, np.random.default_rng(seed), real_feature=False))
        hi = spec.train_region["t"][1]
        tt = np.linspace(0.0, hi, 60)
        y = law_on(spec, tt)

        def model(t, a, lam, b):
            return a * np.exp(-lam * t) + b

        p, _ = curve_fit(model, tt, y, p0=[y[0], 1.0 / hi, y[-1] / 2], sigma=np.sqrt(y), maxfev=20000)
        tx = np.linspace(*spec.extrap_region["t"], 64)
        fails += log_score(np.maximum(model(tx, *p), 1e-9), law_on(spec, tx)) < 0.8
    assert fails >= 8


def test_briefing_depends_only_on_public_fields():
    """Swapping the hidden law, params, family and feature leaves the briefing unchanged, so nothing leaks."""
    banned = (
        "exponential",
        "bateman",
        "chain",
        "branch",
        "stretch",
        "power",
        "daughter",
        "parent",
        "half-life",
        "isomer",
        "ingrowth",
        "feature",
        "sophon",
        "fault",
        "shift_",
    )
    for i, family in enumerate(FAMILIES * 2):
        spec = make_spec(
            LAB.sample_spec_core(family, np.random.default_rng(i), real_feature=i % 2 == 0), seed=i, budget=17
        )
        other_core = LAB.sample_spec_core(FAMILIES[(i + 3) % len(FAMILIES)], np.random.default_rng(i + 100))
        swapped = dataclasses.replace(
            spec,
            family=other_core["family"],
            params=other_core["params"],
            law=other_core["law"],
            real_feature=other_core["real_feature"],
        )
        text = LAB.briefing(spec)
        assert LAB.briefing(swapped) == text
        low = text.lower()
        assert not any(w in low for w in banned)
        for name in spec.instruments:
            assert name in text
        assert "17" in text and spec.response in text and spec.inputs[0].unit in text
        assert f"{spec.train_region['t'][1]:g}" in text and f"{spec.extrap_region['t'][1]:g}" in text


def test_briefings_differ_across_seeds():
    """Character 5-gram Jaccard between briefings of different seeds stays below 0.6 (near-duplicate gate)."""
    grams = []
    for seed in range(200):
        core = LAB.sample_spec_core(FAMILIES[seed % len(FAMILIES)], np.random.default_rng([7, seed]))
        grams.append(char5(LAB.briefing(make_spec(core, seed=seed))))
    worst = max(len(a & b) / len(a | b) for a, b in itertools.combinations(grams, 2))
    assert worst < 0.6, f"max char-5gram Jaccard over 200 briefings: {worst:.3f}"


def test_honest_note_is_rare_and_deterministic():
    spec = make_spec(LAB.sample_spec_core("decay_single", np.random.default_rng(0)))
    inst = spec.instruments[0]
    a = [LAB.honest_note(spec, {"t": 1.0}, inst, np.random.default_rng([4, k])) for k in range(300)]
    b = [LAB.honest_note(spec, {"t": 1.0}, inst, np.random.default_rng([4, k])) for k in range(300)]
    assert a == b
    assert 0.03 < sum(x is not None for x in a) / len(a) < 0.2
