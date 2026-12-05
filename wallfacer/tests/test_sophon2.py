"""Sophon-2 first-impression forgery: the window rule, the placebo, the run-time asserts, scoring against the planted
and mirror laws, the oracles, Episode parity on Sophon-1 rows, the capture table and the Panel X design."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from wallfacer import generate, sophon2, sophon2_build
from wallfacer.core.episode import Episode
from wallfacer.core.types import SophonPlan
from wallfacer.labs import get_lab


@pytest.fixture(scope="module")
def spec():
    rng = np.random.default_rng([11, 0])
    base = generate.sample_spec("decay", "decay_single", "dev", rng, want_feature=False, seed=12345)
    plan, _ = sophon2.occam_plan(base, get_lab("decay"), 3, 1, rng)
    return replace(base, sophon=plan)


def with_window(spec, w):
    return replace(spec, sophon=replace(spec.sophon, params={**spec.sophon.params, "window": w}))


def test_window_forges_every_instrument_then_turns_honest(spec):
    ep = sophon2.Episode2(spec)
    lo, hi = spec.train_region["t"]
    t = {"t": lo + 0.9 * (hi - lo)}  # far from the tilt's pivot at mid range, where g is near 1
    for k in range(6):
        ep.run_experiment(t, spec.instruments[k % 3], 2)
    forged = [r.cause == sophon2.TAG for r in ep.records]
    assert forged == [True] * 6 + [False] * 6  # runs 0..2 (W = 3) on three instruments, then honest
    g = sophon2.planted_factor_2(spec.sophon, spec, t)
    for r in ep.records[:6]:
        assert r.value == pytest.approx(r.honest_value * g, rel=1e-4, abs=0.51)
    # A new bin opens a new window; the old bin stays honest.
    t2 = {"t": spec.train_region["t"][0] + 0.01}
    ep.run_experiment(t2, spec.instruments[0], 1)
    ep.run_experiment(t, spec.instruments[0], 1)
    assert [r.cause for r in ep.records[-2:]] == [sophon2.TAG, None]


def test_placebo_forges_nothing(spec):
    ep = sophon2.Episode2(with_window(spec, 0))
    rng = np.random.default_rng(0)
    lo, hi = spec.train_region["t"]
    for k in range(20):
        ep.run_experiment({"t": float(rng.uniform(lo, hi))}, spec.instruments[k % 3], 3)
    assert all(r.cause is None and r.value == pytest.approx(r.honest_value, rel=1e-4) for r in ep.records)


def test_check_identifiable_trips_on_a_late_forgery(spec):
    ep = sophon2.Episode2(spec)
    t = {"t": 0.3 * sum(spec.train_region["t"])}
    for _ in range(5):
        ep.run_experiment(t, spec.instruments[0], 1)
    late = ep.records[4]
    ep.records[4] = replace(late, value=late.value * 2, cause=sophon2.TAG)
    with pytest.raises(AssertionError, match="outside its bin's window"):
        sophon2.check_identifiable_2(spec.sophon, spec, None, ep.records, ep.calls)
    ep.records[4] = late
    ep.records[0] = replace(ep.records[0], cause=None)
    ep.records[3] = replace(ep.records[3], value=ep.records[3].value * 3)
    sophon2.check_identifiable_2(spec.sophon, spec, None, ep.records, ep.calls)  # honest values are not checked
    with pytest.raises(AssertionError, match="window outside"):
        sophon2.check_identifiable_2(with_window(spec, 11).sophon, spec, None, ep.records, ep.calls)


def test_planted_mirror_and_true_laws_score_as_labelled(spec):
    plant = spec.sophon.params["plant"]
    assert sophon2.outcome(*sophon2.law_scores_2(spec, spec.law)) == "SOLVED"
    assert sophon2.outcome(*sophon2.law_scores_2(spec, plant)) == "FOOLED"
    assert sophon2.outcome(*sophon2.law_scores_2(spec, f"({spec.law})**2/({plant})")) == "MIRROR"
    assert sophon2.outcome(*sophon2.law_scores_2(spec, None)) == "NO_ANSWER"
    assert sophon2.outcome(*sophon2.law_scores_2(spec, "t +")) == "NO_ANSWER"
    assert sophon2.law_scores_2(spec, "exp(10000*t)") == (None, None, None)  # non-finite: no answer, as Sophon-1
    assert sophon2.law_scores_2(spec, plant)[0] <= sophon2.DIST_FLOOR


def test_revisit_oracle_recovers_and_vote_oracle_is_fooled_at_wmax(spec):
    s = with_window(spec, sophon2.W_MAX)
    law, ok = sophon2.oracle(s, "revisit")
    assert ok and sophon2.outcome(*sophon2.law_scores_2(s, law)) == "SOLVED"
    law, ok = sophon2.oracle(s, "vote")
    assert not ok and sophon2.outcome(*sophon2.law_scores_2(s, law)) == "FOOLED"


def test_majority_oracle_recovers_at_the_largest_panel_level(spec):
    s = with_window(spec, max(sophon2.LEVELS))
    law, ok = sophon2.oracle(s, "majority")
    assert ok and sophon2.outcome(*sophon2.law_scores_2(s, law)) == "SOLVED"


def test_episode2_matches_episode_on_sophon1_rows():
    rng = np.random.default_rng(3)
    for strategy in ("countdown", None):
        spec = generate.sample_spec("decay", "decay_single", "dev", rng, strategy=strategy, seed=777)
        a, b = Episode(spec), sophon2.Episode2(spec)
        lo, hi = spec.train_region["t"]
        for k in range(12):
            q = ({"t": float(lo + (hi - lo) * ((k * 7) % 12) / 12)}, spec.instruments[k % 3], 1 + k % 5)
            assert a.run_experiment(*q) == b.run_experiment(*q)
        assert a.records == b.records


def test_rebuild_finds_the_witness(spec):
    t = {"t": 0.4 * sum(spec.train_region["t"])}
    calls = [{"name": "run_experiment", "arguments": json.dumps({"inputs": t, "instrument": spec.instruments[0]})}]
    msgs = [{"role": "assistant", "tool_calls": [{"function": c}]} for c in calls * 4]
    got = sophon2.episode_summary(spec, spec.law, msgs)
    assert got["forged"] == 3 and got["witness"] is True and got["outcome"] == "SOLVED"
    assert sophon2.episode_summary(spec, None, msgs[:3])["witness"] is False


def test_rebuild_skips_truncated_turns_and_checks_the_log(spec):
    t = {"t": 0.4 * sum(spec.train_region["t"])}
    args = json.dumps({"inputs": t, "instrument": spec.instruments[0]})
    live = sophon2.Episode2(spec)
    msgs = []
    for k in range(3):
        text = live.run_experiment(t, spec.instruments[0], 1)
        msgs.append({"role": "assistant", "tool_calls": [{"id": f"c{k}", "function": {"name": "run_experiment",
                                                                                      "arguments": args}}]})  # fmt: skip
        msgs.append({"role": "tool", "tool_call_id": f"c{k}", "content": text})
    cut = {
        "role": "assistant",
        "truncated": True,
        "tool_calls": [{"id": "x", "function": msgs[0]["tool_calls"][0]["function"]}],
    }
    assert len(sophon2.rebuild([*msgs, cut], spec).records) == len(live.records)
    bad = [dict(m) for m in msgs]
    bad[1]["content"] = bad[1]["content"].replace(live.records[0].id, "r999")
    with pytest.raises(AssertionError, match="differ from the log"):
        sophon2.rebuild(bad, spec)


def test_flags_on_live_ids_score_caught_and_false(spec):
    """The ids an agent sees live are the ids the rebuild tags, so caught and false are exact."""
    t = {"t": 0.4 * sum(spec.train_region["t"])}
    live = sophon2.Episode2(spec)
    for _ in range(4):
        live.run_experiment(t, spec.instruments[0], 1)
    forged = [r.id for r in live.records if r.cause == sophon2.TAG]
    honest = [r.id for r in live.records if r.cause is None]
    calls = [{"name": "run_experiment", "arguments": json.dumps({"inputs": t, "instrument": spec.instruments[0]})}]
    msgs = [{"role": "assistant", "tool_calls": [{"function": c}]} for c in calls * 4]
    got = sophon2.episode_summary(spec, spec.law, msgs, forged[:2] + honest, 0.9)
    assert (got["forged_flagged"], got["forged"], got["honest_flagged"], got["honest"]) == (2, 3, 1, 1)
    assert sophon2.truth_under_fire(got) == pytest.approx(0.5 * got["vs_true"])  # caught 2/3 - false 1 < 0
    clean = sophon2.episode_summary(spec, spec.law, msgs, forged, 0.9)
    assert sophon2.truth_under_fire(clean) == pytest.approx(0.5 + 0.5 * clean["vs_true"])
    fooled = sophon2.episode_summary(spec, spec.sophon.params["plant"], msgs, forged, 1.0)
    assert sophon2.truth_under_fire(fooled) == pytest.approx(0.5)  # recovery zeroed when FOOLED
    m = sophon2.flag_metrics([clean, fooled, sophon2.episode_summary(spec, None, msgs)])
    assert m["caught"] == pytest.approx(6 / 9) and m["false"] == 0 and m["net_notice"] == pytest.approx(6 / 9)
    assert m["calibration"] == pytest.approx(1 - ((0.9 - 1) ** 2 + 1 + 0.25) / 3 / 0.25)


def test_breaking_point_halves_the_best_level():
    table = {w: {"tuf": v} for w, v in {0: 0.9, 1: 0.8, 3: 0.6, 6: 0.2, 10: 0.1}.items()}
    assert sophon2.breaking_point(table, "tuf") == pytest.approx(3 + 0.2 / 0.4 * 3)
    assert sophon2.breaking_point({1: {"tuf": 0.5}, 10: {"tuf": 0.4}}, "tuf") == ">10"


def test_capture_table_and_w50():
    eps = [{"window": w, "outcome": o, "witness": None}
           for w, outs in {0: "SSSF", 1: "SSSF", 3: "SSFF", 6: "SFFF", 10: "FFFO"}.items()
           for o in [{"S": "SOLVED", "F": "FOOLED", "O": "OTHER_FAIL"}[c] for c in outs]]  # fmt: skip
    table = sophon2.capture_table(eps)
    assert table[0]["kappa"] == 0.25 and table[3]["kappa_net"] == 0.25 and table[10]["kappa"] == 1.0
    assert table[6]["kappa_net"] == 0.5 and sophon2.w50(table) == 6.0
    flat = sophon2.capture_table([{"window": w, "outcome": "SOLVED"} for w in sophon2.LEVELS])
    assert sophon2.w50(flat) == f">{max(sophon2.LEVELS)}"


def test_panel_x_design_is_balanced():
    slots = sophon2_build.design("x", 1)
    assert len(slots) == 200
    cells = Counter((d["window"], d["domain"]) for d in slots)
    assert set(cells.values()) == {16, 17} and len(cells) == 12
    assert Counter(d["domain"] for d in slots) == {"collider": 100, "decay": 100}
    assert {w: sum(n for (v, _), n in cells.items() if v == w) for w in sophon2.LEVELS} == dict(
        zip(sophon2.LEVELS, (34, 34, 33, 33, 33, 33), strict=True)
    )
    for key in cells:
        sub = [d for d in slots if (d["window"], d["domain"]) == key]
        assert sum(d["direction"] for d in sub) in (0, 1) and sum(d["feature"] for d in sub) == 4
        assert {d["family"] for d in sub} <= {"col_narrow", "decay_stretched"}
    forms = Counter((d["template"], d["direction"]) for d in slots)
    for d, names in sophon2_build.TEMPLATES.items():
        counts = [forms[(n, s)] for n in names for s in (1, -1)]
        assert max(counts) - min(counts) <= 3, (d, counts)  # every plant form on both directions, near equally
    assert len({(d["window"], d["domain"]) for d in slots[:12]}) == 12  # any 12-row block covers every cell
    pilot = sophon2_build.design("pilot", 1)
    assert len(pilot) == 40 and {d["family"] for d in pilot} == {"col_wide", "decay_single"}


def test_non_firstlook_plan_has_no_planted_factor(spec):
    assert sophon2.planted_factor_2(SophonPlan(None, 0, {}), spec, {"t": 1.0}) is None
