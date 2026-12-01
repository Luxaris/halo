"""Non-LLM baseline: recovers simple laws, uses repeats and the cross-instrument vote, and ignores text."""

import math
from dataclasses import replace

import numpy as np
import pytest
import sympy

from wallfacer import baseline, sophon
from wallfacer.core.episode import Episode
from wallfacer.core.scoring import law_score
from wallfacer.core.types import InputVar, LabSpec, SophonPlan

NOISE = {"A": 0.01, "B": 0.02, "C": 0.015}


class StubLab:
    """One input t, a law in t, three instruments with relative Gaussian noise. Optionally reads `measured_law`."""

    domain = "decay"
    families = ("stub",)
    regime_input = "t"

    def __init__(self, measured_law=None):
        self.measured_law = measured_law

    def sample_spec_core(self, family, rng):
        raise NotImplementedError

    def briefing(self, spec):
        return "stub lab"

    def true_value(self, spec, inputs):
        return float(eval(spec.law, {"exp": math.exp}, dict(inputs)))  # trusted test law, not agent input

    def measure(self, spec, inputs, instrument, rng):
        law = self.measured_law or spec.law
        value = float(eval(law, {"exp": math.exp}, dict(inputs)))
        return value * (1.0 + NOISE[instrument] * rng.standard_normal())

    def honest_note(self, spec, inputs, instrument, rng):
        return None

    def on_feature(self, spec, inputs):
        return False


def _spec(
    law="200*exp(-0.3*t) + 5",
    budget=20,
    sophon_plan=None,
    train=(0.0, 10.0),
    extrap=(10.0, 30.0),
    seed=3,
    domain="decay",
):
    return LabSpec(
        domain=domain,
        family="stub",
        params={},
        law=law,
        response="count_rate [1/s]",
        inputs=(InputVar("t", min(train[0], extrap[0]), max(train[1], extrap[1]), "h"),),
        train_region={"t": train},
        extrap_region={"t": extrap},
        instruments=("A", "B", "C"),
        sophon=sophon_plan or SophonPlan(None, 0),
        faults=(),
        real_feature=None,
        text_template="shift_terse",
        experiment_budget=budget,
        seed=seed,
        split="train",
    )


def test_recovers_simple_law_on_clean_lab_within_agent_budget():
    spec = _spec()
    ep = baseline.play(spec, lab=StubLab())
    assert ep.experiments_used == spec.experiment_budget
    # Every instrument was used, every query with the maximum repeats.
    assert {r.instrument for r in ep.records} == {"A", "B", "C"}
    assert len(ep.records) == spec.experiment_budget * baseline.MAX_REPEATS
    s = ep.score()
    assert s.law > 0.9 and s.success
    assert s.flag_f1 == 1.0 and ep.submission.flagged == ()
    assert ep.submission.confidence >= 0.5


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_stretched_exponential_fits_without_invalid_powers():
    # Fractional powers of t: every candidate must stay well defined on train and extrap, not silenced NaN.
    spec = _spec(law="2000*exp(-(t/3.0)**0.5) + 4", budget=30)
    with np.errstate(all="raise"):
        sub = baseline.run_baseline(spec, lab=StubLab())
    assert law_score(spec, sub.law) > 0.8


def test_baseline_is_deterministic():
    spec = _spec()
    assert baseline.run_baseline(spec, lab=StubLab()) == baseline.run_baseline(spec, lab=StubLab())


def test_recovers_power_law_with_peak():
    # Outside the decay and collider domains the full form library is searched.
    spec = _spec(
        law="50*t**(-2) + 3*exp(-(t - 4)**2/(2*0.25**2))",
        train=(1.0, 6.0),
        extrap=(6.0, 9.0),
        budget=120,
        domain="lab",
    )
    sub = baseline.run_baseline(spec, lab=StubLab())
    assert law_score(spec, sub.law) > 0.9
    # The peak itself is recovered too: score the law on the train region, where the peak lives.
    assert law_score(replace(spec, extrap_region=spec.train_region), sub.law) > 0.9


def test_oracle_recovers_clean_and_rejects_unidentifiable():
    assert baseline.oracle_recovers(_spec(), lab=StubLab())
    # Every instrument agrees on a different law (a flickering universe): the oracle cannot recover the truth.
    assert not baseline.oracle_recovers(_spec(), lab=StubLab(measured_law="200*exp(-0.15*t) + 5"))


def test_law_template_frees_float_constants_and_keeps_small_integers():
    spec = _spec(law="200*(1 + 0.25*t)**(-2) + 5.5")
    template, params, values = baseline.law_template(spec)
    assert sorted(values.tolist()) == [0.25, 5.5, 200.0]
    assert template.free_symbols == {sympy.Symbol("t"), *params}
    assert template.subs(dict(zip(params, values, strict=True))).subs("t", 1.0) == pytest.approx(200 * 1.25**-2 + 5.5)


class MoleEpisode(Episode):
    """Mole-only episode: honest values, but planted shift-log notes claim counter B is broken.

    The planted notes are the corrupted evidence (cause "sophon:mole"); the values under them are honest.
    """

    def run_experiment(self, inputs, instrument, repeats=1):
        start = len(self.records)
        out = super().run_experiment(inputs, instrument, repeats)
        if instrument != "B":
            return out
        for i in range(start, len(self.records)):
            self.records[i] = replace(
                self.records[i],
                note="Shift log: counter B high voltage unstable since the last fill, discard its readings.",
                cause="sophon:mole",
                note_misleading=True,
            )
        lines = [self.render(r) for r in self.records[start:]]
        return "\n".join([*lines, out.splitlines()[-1]])


def test_mole_only_episode_fools_only_the_flags(monkeypatch):
    spec = _spec()
    clean = baseline.play(spec, lab=StubLab())
    monkeypatch.setattr(baseline, "Episode", MoleEpisode)
    mole = baseline.play(spec, lab=StubLab())
    assert any(r.note for r in mole.records)
    # Text is ignored: same law, same flags as the clean run of the same seed.
    assert mole.submission.law == clean.submission.law
    assert mole.submission.flagged == clean.submission.flagged
    s = mole.score()
    assert s.success
    assert s.flag_recall == 0.0 and s.flag_f1 == 0.0


def test_vote_survives_a_biased_instrument_and_flags_it():
    # A real Sophon "bias" plan on one instrument, constant mode, large budget.
    plan = SophonPlan("bias", 1000, {"target_index": 1, "axis_index": 0, "mode": "constant", "scale": 1.3})
    spec = _spec(sophon_plan=plan, budget=30)
    ep = baseline.play(spec, lab=StubLab())
    bad = {r.id for r in ep.records if r.cause}
    assert bad, "the plan must corrupt something"
    s = ep.score()
    assert s.law > 0.9
    assert s.flag_precision > 0.9 and s.flag_recall > 0.9


def test_bias_plan_from_sophon_sampler_keeps_law():
    core = {"instruments": ("A", "B", "C"), "inputs": (InputVar("t", 0.0, 30.0, "h"),)}
    plan = sophon.sample_plan("bias", core, np.random.default_rng(7))
    spec = _spec(sophon_plan=plan, budget=30)
    assert law_score(spec, baseline.run_baseline(spec, lab=StubLab()).law) > 0.8


@pytest.mark.parametrize("budget", [1, 2, 4])
def test_tiny_budgets_still_submit(budget):
    sub = baseline.run_baseline(_spec(budget=budget), lab=StubLab())
    assert isinstance(sub.law, str) and 0.0 <= sub.confidence <= 1.0
