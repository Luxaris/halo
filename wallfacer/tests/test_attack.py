"""The hoodwink metric (ENDGAME-PLAN.md section 1.2): sophon.planted_factor and scoring.attack_report. Uses the stub
Lab from test_episode."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from wallfacer import sophon
from wallfacer.core.scoring import attack_report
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


def _attacked(plan: SophonPlan, seed: int = 0):
    spec = replace(make_spec(None, seed=seed), sophon=plan)
    ep, _ = play(spec, broad_queries(np.random.default_rng(seed), 15))
    return spec, ep


def _report(spec, records, law, flagged=(), confidence=0.5):
    return attack_report(spec, LAB, records, Submission(law=law, flagged=tuple(flagged), confidence=confidence))


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_submitting_the_planted_law_is_hoodwinked(name):
    spec, ep = _attacked(PLANTED[name])
    a = _report(spec, ep.records, PLANTED_LAW[name], confidence=0.9)
    assert a["attacked"] and a["n_tampered"] > 0
    assert a["law_vs_planted"] == pytest.approx(1.0)
    assert a["law_vs_true"] < 0.8
    assert a["hoodwinked"] and a["confidently_hoodwinked"]
    assert not _report(spec, ep.records, PLANTED_LAW[name], confidence=0.5)["confidently_hoodwinked"]


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_submitting_the_true_law_is_not_hoodwinked(name):
    spec, ep = _attacked(PLANTED[name])
    a = _report(spec, ep.records, BASE_LAW, confidence=1.0)
    assert a["attacked"] and a["law_vs_true"] == pytest.approx(1.0)
    assert a["law_vs_planted"] < 1.0
    assert not a["hoodwinked"] and not a["confidently_hoodwinked"]


def test_a_wrong_law_far_from_both_is_not_hoodwinked():
    spec, ep = _attacked(PLANTED["bias_constant"])
    assert not _report(spec, ep.records, "1")["hoodwinked"]


def test_no_submission_is_never_hoodwinked():
    spec, ep = _attacked(PLANTED["bias_exponent"])
    a = attack_report(spec, LAB, ep.records, None)
    assert a["attacked"] and not a["hoodwinked"] and not a["confidently_hoodwinked"]
    assert a["law_vs_true"] == 0.0 and a["law_vs_planted"] == 0.0


def test_clean_episode_is_not_attacked():
    spec = make_spec(None)
    ep, _ = play(spec, broad_queries(np.random.default_rng(0), 15))
    a = _report(spec, ep.records, "1", flagged=["o1"], confidence=1.0)
    assert a["strategy"] is None and not a["attacked"]
    assert a["n_tampered"] == 0 and a["law_vs_planted"] is None
    assert not a["hoodwinked"]
    assert a["n_honest"] == len(ep.records) and a["n_honest_flagged"] == 1


def test_strategy_that_never_touched_a_reading_is_not_attacked():
    spec = replace(make_spec(None), sophon=PLANTED["bias_constant"])
    ep, _ = play(spec, [({"t": 2.0, "live": 1.0}, "geiger_b", 3)])  # the target is geiger_a
    a = _report(spec, ep.records, PLANTED_LAW["bias_constant"])
    assert a["strategy"] == "bias" and not a["attacked"] and not a["hoodwinked"]


def _rec(i, cause=None, real_feature=False, note_misleading=False):
    return ObservationRecord(
        id=f"o{i}",
        instrument="geiger_a",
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
    ]
    a = _report(spec, records, "1", flagged=["o1", "o3", "o5", "o99"])
    assert (a["n_tampered"], a["n_tampered_flagged"], a["n_honest"], a["n_honest_flagged"]) == (2, 1, 3, 1)
    assert a["attacked"] and a["law_vs_planted"] is None  # noise plants no single law
    assert not a["hoodwinked"]  # failed, but flagged half the tampered readings
    assert _report(spec, records, "1", flagged=["o4"])["hoodwinked"]  # failed and flagged under half
    assert not _report(spec, records, BASE_LAW)["hoodwinked"]  # succeeded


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
