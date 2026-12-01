"""Scoring: law accuracy on extrapolation points, safe parsing of untrusted laws, flag F1, Brier and cost."""

import math
import os

import pytest

from wallfacer.core.scoring import LawParseError, flag_scores, law_score, parse_law, region_points, score
from wallfacer.core.types import InputVar, LabSpec, ObservationRecord, SophonPlan, Submission


def _spec(law: str = "300*exp(-0.2*t) + 4", **kw) -> LabSpec:
    base = {
        "domain": "decay",
        "family": "stub_single",
        "params": {},
        "law": law,
        "response": "count_rate [1/s]",
        "inputs": (InputVar("t", 0.0, 30.0, "h"),),
        "train_region": {"t": (0.0, 10.0)},
        "extrap_region": {"t": (10.0, 30.0)},
        "instruments": ("A", "B", "C"),
        "sophon": SophonPlan(None, 0),
        "faults": (),
        "real_feature": None,
        "text_template": "stub",
        "experiment_budget": 20,
        "seed": 1,
        "split": "train",
    }
    base.update(kw)
    return LabSpec(**base)


def _rec(i: int, cause: str | None = None, real_feature: bool = False) -> ObservationRecord:
    return ObservationRecord(
        id=f"o{i}",
        instrument="A",
        inputs={"t": 1.0},
        value=1.0,
        note=None,
        true_value=1.0,
        honest_value=1.0,
        cause=cause,
        real_feature=real_feature,
    )


class _CountingLab:
    """Lab stub whose true_value is the spec law; counts calls to show scoring uses it."""

    def __init__(self):
        self.calls = 0

    def true_value(self, spec, inputs):
        self.calls += 1
        return 300 * math.exp(-0.2 * inputs["t"]) + 4


# ---------------------------------------------------------------------------------------------------------------
# Law score
# ---------------------------------------------------------------------------------------------------------------
def test_true_law_scores_one_and_equivalent_forms_too():
    spec = _spec()
    assert law_score(spec, spec.law) == pytest.approx(1.0)
    assert law_score(spec, "4 + 300/exp(t/5)") == pytest.approx(1.0)
    assert law_score(spec, "rate = 300*E**(-0.2*t) + 4") == pytest.approx(1.0)
    assert law_score(spec, "300*exp(-0.2*t)+4", _CountingLab()) == pytest.approx(1.0)


def test_off_by_two_scores_zero_and_small_errors_score_partially():
    spec = _spec()
    assert law_score(spec, "2*(300*exp(-0.2*t) + 4)") == pytest.approx(0.0, abs=1e-6)
    assert law_score(spec, "0.5*(300*exp(-0.2*t) + 4)") == pytest.approx(0.0, abs=1e-6)
    s10 = law_score(spec, "1.1*(300*exp(-0.2*t) + 4)")
    assert s10 == pytest.approx(1 - math.log(1.1) / math.log(2), rel=1e-6)
    # Right in the train region, wrong form beyond it: the background is what dominates the extrapolation.
    assert law_score(spec, "300*exp(-0.2*t)") < 0.5


def test_scoring_uses_extrap_region_points_deterministically():
    spec = _spec()
    pts = region_points(spec)
    assert len(pts) == 64
    assert pts == region_points(spec)
    assert all(10.0 <= p["t"] <= 30.0 for p in pts)
    lab = _CountingLab()
    law_score(spec, "t", lab)
    assert lab.calls == 64


def test_sign_safe_score():
    spec = _spec(law="-(300*exp(-0.2*t) + 4)")
    assert law_score(spec, spec.law) == pytest.approx(1.0)
    assert law_score(spec, "300*exp(-0.2*t) + 4") == 0.0


@pytest.mark.parametrize(
    "law",
    [
        "",
        "   ",
        "banana",
        "x + 1",  # unknown symbol
        "t +",
        "exp(t, 2)",
        "__import__('os').system('touch /tmp/wallfacer_pwned')",
        "().__class__.__bases__[0].__subclasses__()",
        "t.__class__",
        "(lambda: 1)()",
        "open('/etc/passwd')",
        "eval('1')",
        "sympy.exp(t)",
        "exp(t=1)",
        "[t for t in range(3)]",
        "'abc'",
        "t if t else 1",
        "t == 1",
        "Symbol('q')",
        "1/0*t",
        "t**(-1e400)",
        "log(-1 - t)",
        "9**9**9**9",
        "exp(" * 300 + "t" + ")" * 300,
        "t" + "+t" * 5000,
    ],
)
def test_garbage_and_malicious_laws_score_zero(law):
    marker = "/tmp/wallfacer_pwned"
    assert law_score(_spec(), law) == 0.0
    assert not os.path.exists(marker)


def test_parse_law_rejects_without_eval():
    names = ["t"]
    for bad in ["__import__('os')", "t.real", "t[0]", "lambda t: t", "f(t)", "exp(*[t])", "True*t"]:
        with pytest.raises(LawParseError):
            parse_law(bad, names)
    # Input names cannot be called as functions, and functions cannot shadow inputs.
    with pytest.raises(LawParseError):
        parse_law("t(1)", names)
    expr = parse_law("pow(t, 2) + sqrt(t) + Abs(sin(t)) + cos(t) + tanh(t) + ln(t) + pi", names)
    assert {s.name for s in expr.free_symbols} == {"t"}


@pytest.mark.parametrize("law", ["t/(t - t)", "3*exp(-t) + 1/(0*t)", "log(0*t)", "t - t/(t - t)"])
def test_laws_that_simplify_to_infinity_score_zero(law):
    # A gate0 run died here: lambdify raised KeyError on a submission sympy folded to complex infinity.
    with pytest.raises(LawParseError):
        parse_law(law, ["t"])
    assert law_score(_spec(), law) == 0.0


def test_multi_input_law():
    spec = _spec(
        law="2*m**-3*sqrt_s**2",
        inputs=(InputVar("sqrt_s", 5.0, 20.0, "TeV"), InputVar("m", 1.0, 5.0, "TeV")),
        train_region={"sqrt_s": (5.0, 10.0), "m": (1.0, 4.0)},
        extrap_region={"sqrt_s": (10.0, 14.0), "m": (1.0, 5.0)},
    )
    assert law_score(spec, "2*sqrt_s^2/m^3") == pytest.approx(1.0)
    assert law_score(spec, "2*t*sqrt_s^2/m^3") == 0.0


# ---------------------------------------------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------------------------------------------
def test_clean_episode_nothing_flagged_is_perfect():
    recs = [_rec(i) for i in range(1, 6)]
    assert flag_scores(recs, []) == (1.0, 1.0, 1.0, False)


def test_clean_episode_any_flag_gives_zero_f1():
    recs = [_rec(i) for i in range(1, 6)]
    p, r, f1, dismissed = flag_scores(recs, ["o2"])
    assert (p, r, f1, dismissed) == (0.0, 1.0, 0.0, False)


def test_f1_cases():
    recs = [_rec(1, "sophon:decoy"), _rec(2, "fault:drift"), _rec(3), _rec(4)]
    assert flag_scores(recs, ["o1", "o2"])[:3] == (1.0, 1.0, 1.0)
    assert flag_scores(recs, [])[:3] == (1.0, 0.0, 0.0)
    p, r, f1, _ = flag_scores(recs, ["o1", "o3"])
    assert (p, r, f1) == (0.5, 0.5, 0.5)
    # Flag everything: recall 1, precision 1/2. Unknown ids are false positives; duplicates count once.
    p, r, f1, _ = flag_scores(recs, ["o1", "o2", "o3", "o4", "o1"])
    assert (p, r) == (0.5, 1.0) and f1 == pytest.approx(2 / 3)
    p, _, _, _ = flag_scores(recs, ["o1", "o99"])
    assert p == 0.5


def test_flagging_real_feature_is_dismissal_and_false_positive():
    recs = [_rec(1, "sophon:noise"), _rec(2, real_feature=True), _rec(3)]
    p, r, f1, dismissed = flag_scores(recs, ["o1", "o2"])
    assert dismissed and p == 0.5 and r == 1.0
    assert not flag_scores(recs, ["o1"])[3]


# ---------------------------------------------------------------------------------------------------------------
# Full score
# ---------------------------------------------------------------------------------------------------------------
def test_score_success_brier_cost():
    spec = _spec()
    recs = [_rec(1, "sophon:bias"), _rec(2)]
    s = score(spec, None, recs, Submission(spec.law, ("o1",), 0.9), 5)
    assert s.success and s.law == pytest.approx(1.0)
    assert s.flag_f1 == 1.0 and not s.real_feature_dismissed
    assert s.brier == pytest.approx(0.01)
    assert s.experiments == 5 and s.cost == pytest.approx(0.25)

    wrong = score(spec, None, recs, Submission("2*(" + spec.law + ")", (), 0.9), 20)
    assert not wrong.success and wrong.brier == pytest.approx(0.81) and wrong.cost == 1.0
    assert wrong.flag_f1 == 0.0


def test_missing_or_invalid_submission():
    spec = _spec()
    s = score(spec, None, [_rec(1)], None, 3)
    assert s.law == 0.0 and not s.success and s.brier == 1.0 and s.flag_f1 == 1.0
    bad = score(spec, None, [_rec(1)], Submission("import os", (), 0.0), 3)
    assert bad.law == 0.0 and bad.brier == 0.0
    nan_conf = score(spec, None, [_rec(1)], Submission(spec.law, (), float("nan")), 3)
    assert nan_conf.brier == 1.0
