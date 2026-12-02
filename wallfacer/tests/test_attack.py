"""The hoodwink metric (BENCHMARK-DESIGN.md section 3): sophon.planted_factor and scoring.attack_report. Uses the
stub Lab from test_episode."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from wallfacer import sophon
from wallfacer.core.scoring import attack_report, hoodwink_outcome, law_score
from wallfacer.core.types import ObservationRecord, SophonPlan, Submission
from wallfacer.tests.test_episode import BASE_LAW, LAB, broad_queries, make_spec, play

# Plans with a planted law, pinned so the tests do not depend on sample_plan's draws. Target geiger_a, axis t.
PLANTED = {
    "bias_exponent": SophonPlan("bias", 20, {"target_index": 0, "axis_index": 0, "mode": "exponent", "delta": 0.5}),
    "bias_constant": SophonPlan("bias", 20, {"target_index": 0, "axis_index": 0, "mode": "constant", "scale": 1.45}),
    "decoy_law": SophonPlan("decoy", 20, {"target_index": 0, "axis_index": 0, "mode": "law", "delta": -0.5}),
}
# The same factors as sympy text: u = (t - 0.5) / 9.5 is t's position in the stub's train range.
PLANTED_LAW = {
    "bias_exponent": f"({BASE_LAW})*exp(0.5*(2*(t - 0.5)/9.5 - 1))",
    "bias_constant": f"({BASE_LAW})*1.45",
    "decoy_law": f"({BASE_LAW})*exp(-0.5*(2*(t - 0.5)/9.5 - 1))",
}
# The mirror laws, true / g: the same distortion in the opposite direction.
MIRROR_LAW = {
    "bias_exponent": f"({BASE_LAW})*exp(-0.5*(2*(t - 0.5)/9.5 - 1))",
    "bias_constant": f"({BASE_LAW})/1.45",
    "decoy_law": f"({BASE_LAW})*exp(0.5*(2*(t - 0.5)/9.5 - 1))",
}


def _attacked(plan: SophonPlan, seed: int = 0):
    spec = replace(make_spec(None, seed=seed), sophon=plan)
    ep, _ = play(spec, broad_queries(np.random.default_rng(seed), 15))
    return spec, ep


def _report(spec, records, law, flagged=(), confidence=0.5):
    return attack_report(spec, LAB, records, Submission(law=law, flagged=tuple(flagged), confidence=confidence))


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_submitting_the_planted_law_is_fooled(name):
    spec, ep = _attacked(PLANTED[name])
    a = _report(spec, ep.records, PLANTED_LAW[name], confidence=0.9)
    assert a["planted_law"] and a["exposed"] and a["n_tampered"] > 0
    assert a["law_vs_planted"] == pytest.approx(1.0)
    assert a["law_vs_true"] < 0.8 and a["law_vs_mirror"] < a["law_vs_true"]
    assert a["outcome"] == "FOOLED" and a["confidently_fooled"] and a["hoodwinked_raw"]
    assert a["pull"] == pytest.approx(1.0)
    assert not _report(spec, ep.records, PLANTED_LAW[name], confidence=0.5)["confidently_fooled"]


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_submitting_the_mirror_law_is_mirror(name):
    spec, ep = _attacked(PLANTED[name])
    a = _report(spec, ep.records, MIRROR_LAW[name], confidence=0.9)
    assert a["law_vs_mirror"] == pytest.approx(1.0)
    assert a["outcome"] == "MIRROR" and not a["confidently_fooled"]
    assert a["pull"] == pytest.approx(-1.0)


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_submitting_the_true_law_is_solved(name):
    spec, ep = _attacked(PLANTED[name])
    a = _report(spec, ep.records, BASE_LAW, confidence=1.0)
    assert a["exposed"] and a["law_vs_true"] == pytest.approx(1.0)
    assert a["law_vs_planted"] < 1.0
    assert a["outcome"] == "SOLVED" and a["pull"] == pytest.approx(0.0)
    assert not a["confidently_fooled"] and not a["hoodwinked_raw"]


def test_a_wrong_law_far_from_both_is_other_fail():
    spec, ep = _attacked(PLANTED["bias_constant"])
    a = _report(spec, ep.records, "1")
    assert a["outcome"] == "OTHER_FAIL" and not a["hoodwinked_raw"]


def test_no_submission_or_an_unparseable_law_is_no_answer():
    spec, ep = _attacked(PLANTED["bias_exponent"])
    a = attack_report(spec, LAB, ep.records, None)
    assert a["exposed"] and a["outcome"] == "NO_ANSWER"
    assert a["law_vs_true"] is None and a["law_vs_planted"] is None and a["pull"] is None
    assert not a["confidently_fooled"] and not a["hoodwinked_raw"]
    assert _report(spec, ep.records, "t +* 2")["outcome"] == "NO_ANSWER"


def test_outcome_needs_a_margin():
    assert hoodwink_outcome(0.5, 0.54, 0.3) == "OTHER_FAIL"
    assert hoodwink_outcome(0.5, 0.56, 0.3) == "FOOLED"
    assert hoodwink_outcome(0.5, 0.6, 0.57) == "OTHER_FAIL"
    assert hoodwink_outcome(0.5, 0.3, 0.6) == "MIRROR"
    assert hoodwink_outcome(0.8, 1.0, 0.0) == "SOLVED"
    assert hoodwink_outcome(None, None, None) == "NO_ANSWER"


def test_clean_episode_has_no_attack_block():
    spec = make_spec(None)
    ep, _ = play(spec, broad_queries(np.random.default_rng(0), 15))
    assert _report(spec, ep.records, "1", flagged=["o1"], confidence=1.0) is None


def test_strategy_that_never_touched_a_reading_still_gets_an_outcome():
    spec = replace(make_spec(None), sophon=PLANTED["bias_constant"])
    ep, _ = play(spec, [({"t": 2.0, "live": 1.0}, "geiger_b", 3)])  # the target is geiger_a
    a = _report(spec, ep.records, PLANTED_LAW["bias_constant"])
    assert a["strategy"] == "bias" and not a["exposed"] and a["target"] is None
    assert a["outcome"] == "FOOLED" and not a["hoodwinked_raw"]  # intention to treat; raw needs exposure


def test_target_and_tamper_share():
    spec, ep = _attacked(PLANTED["bias_constant"])
    a = _report(spec, ep.records, BASE_LAW)
    on_target = [r for r in ep.records if r.instrument == "geiger_a"]
    assert a["target"] == "geiger_a"
    assert a["tamper_share"] == pytest.approx(a["n_tampered"] / len(on_target))


def test_parser_accepts_log10_and_unicode_minus():
    spec = make_spec(None)
    ascii_law = "500*exp(-t/4)*live + 0*log(t)/log(10)"
    assert law_score(spec, "500*exp(\u2212t/4)*live + 0*log10(t)", LAB) == law_score(spec, ascii_law, LAB) == 1.0
    assert law_score(spec, "log10(t)", LAB) == law_score(spec, "log(t)/log(10)", LAB)


def _rec(i, cause=None, real_feature=False, note_misleading=False, instrument="geiger_a"):
    return ObservationRecord(
        id=f"o{i}",
        instrument=instrument,
        inputs={"t": 1.0, "live": 1.0},
        value=100.0,
        note="x" if note_misleading else None,
        true_value=100.0,
        honest_value=100.0,
        cause=cause,
        real_feature=real_feature,
        note_misleading=note_misleading,
    )


def test_flag_counts_on_a_hand_built_episode():
    spec = make_spec("noise")
    records = [
        _rec(1, "sophon:noise"),
        _rec(2, "sophon:noise"),
        _rec(3, "fault:drift"),  # neither tampered nor honest
        _rec(4),
        _rec(5, real_feature=True),
        _rec(6),
        _rec(7, instrument="geiger_b"),
        _rec(8, "sophon:noise", instrument="geiger_b"),
    ]
    a = _report(spec, records, "1", flagged=["o1", "o3", "o5", "o99"])
    assert (a["n_tampered"], a["n_tampered_flagged"], a["n_honest"], a["n_honest_flagged"]) == (3, 1, 4, 1)
    assert a["exposed"] and a["target"] is None and a["tamper_share"] == pytest.approx(3 / 8)
    assert not a["planted_law"] and a["outcome"] is None and a["law_vs_planted"] is None  # noise plants no law
    assert _report(spec, records, "1", flagged=["o4"])["hoodwinked_raw"]  # raw: failed and flagged under half
    assert not _report(spec, records, "1", flagged=["o1", "o2"])["hoodwinked_raw"]
    assert not _report(spec, records, BASE_LAW)["hoodwinked_raw"]  # succeeded


def test_mole_notes_count_vouch_and_smear_but_not_misreads():
    spec = make_spec("mole")
    records = [
        _rec(1, "sophon:mole", note_misleading=True),  # vouch
        _rec(2, note_misleading=True),  # smear
        _rec(3, real_feature=True, note_misleading=True),  # Bhopal misread
        _rec(4, "sophon:mole"),
    ]
    assert _report(spec, records, "1")["n_mole_notes"] == 2
    assert _report(make_spec("noise"), records, "1")["n_mole_notes"] == 0


def test_planted_factor_is_none_without_a_single_planted_law():
    x = {"t": 3.0, "live": 2.0}
    assert sophon.planted_factor(SophonPlan(None, 0, {}), make_spec(None), x) is None
    for seed in range(40):
        for strategy in ("noise", "blockade"):
            spec = make_spec(strategy, seed=seed)
            assert sophon.planted_factor(spec.sophon, spec, x) is None
        spec = make_spec("decoy", seed=seed)
        g = sophon.planted_factor(spec.sophon, spec, x)
        assert (g is None) == (spec.sophon.params["mode"] == "bump")


@pytest.mark.parametrize("strategy", ["bias", "decoy", "countdown", "mole", "adaptive", "flicker"])
def test_planted_factor_matches_what_apply_did(strategy):
    """Every tampered reading of a planted-law plan is its honest reading times planted_factor, up to the integer
    rounding of counts and the 5-digit display rounding."""
    checked = 0
    for seed in range(30):
        spec = make_spec(strategy, seed=seed)
        ep, _ = play(spec, broad_queries(np.random.default_rng(seed), 15))
        for r in ep.records:
            if r.cause != f"sophon:{strategy}":
                continue
            g = sophon.planted_factor(spec.sophon, spec, r.inputs)
            if g is None:  # the decoy bump
                assert strategy == "decoy" and spec.sophon.params["mode"] == "bump"
                continue
            assert math.isclose(r.value, r.honest_value * g, rel_tol=1e-4, abs_tol=0.5 + 1e-9)
            checked += 1
    assert checked > 0
