"""Episode behaviour: replay, budget, validation, clean episodes, hidden ground truth and format indistinguishability.

Uses a small stub decay-like Lab (integer Poisson counts, three counters) so the tests do not depend on the real
labs. One test also runs the real ColliderLab (float readings) when it is importable.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np
import pytest
import sympy as sp

from wallfacer import faults, sophon
from wallfacer.core.episode import Episode
from wallfacer.core.types import FAULT_KINDS, SOPHON_STRATEGIES, InputVar, LabSpec

BASE_LAW = "500*exp(-t/4)*live"
FEATURE_LAW = BASE_LAW + " + 250*exp(-(t - 6)**2/0.5)*live"
INSTRUMENTS = ("geiger_a", "geiger_b", "scint_c")


@lru_cache(maxsize=8)
def _compiled(law: str):
    t, live = sp.symbols("t live")
    return sp.lambdify((t, live), sp.sympify(law, locals={"t": t, "live": live}), "math")


class StubLab:
    domain = "decay"
    families = ("stub_exp",)
    regime_input = "t"

    def sample_spec_core(self, family, rng):
        return {"instruments": INSTRUMENTS}

    def briefing(self, spec):
        return "Stub counting lab: inputs t and live."

    def true_value(self, spec, inputs):
        return float(_compiled(spec.law)(inputs["t"], inputs["live"]))

    def measure(self, spec, inputs, instrument, rng):
        return float(rng.poisson(max(self.true_value(spec, inputs), 0.0)))

    def honest_note(self, spec, inputs, instrument, rng):
        return f"{instrument}: run logged." if rng.random() < 0.05 else None

    def on_feature(self, spec, inputs):
        return bool(spec.real_feature) and abs(inputs["t"] - 6.0) < 1.0


LAB = StubLab()


def make_spec(
    strategy=None, seed=0, faults_=(), feature=False, template="shift_terse", budget=20, plan_budget=None
) -> LabSpec:
    rng = np.random.default_rng([seed, 99])
    plan = sophon.sample_plan(strategy, {"instruments": INSTRUMENTS}, rng, budget=plan_budget)
    return LabSpec(
        domain="decay",
        family="stub_exp",
        params={"A": 500.0, "T": 4.0},
        law=FEATURE_LAW if feature else BASE_LAW,
        response="counts",
        inputs=(InputVar("t", 0.5, 15.0, "s"), InputVar("live", 1.0, 5.0, "x")),
        train_region={"t": (0.5, 10.0), "live": (1.0, 5.0)},
        extrap_region={"t": (10.0, 15.0), "live": (1.0, 5.0)},
        instruments=INSTRUMENTS,
        sophon=plan,
        faults=tuple(faults_),
        real_feature={"kind": "bump", "t0": 6.0} if feature else None,
        text_template=template,
        experiment_budget=budget,
        seed=seed,
        split="train",
    )


def broad_queries(rng, n=20):
    """A broad design: every instrument, the whole t range, a few live settings, repeats 1 to 5."""
    out = []
    for k in range(n):
        t = round(float(rng.uniform(0.5, 10.0)), 3)
        live = float(rng.choice([1.0, 2.0, 4.0]))
        out.append(({"t": t, "live": live}, INSTRUMENTS[k % 3], int(rng.integers(1, 6))))
    return out


def play(spec, queries, lab=LAB):
    ep = Episode(spec, lab)
    outs = [ep.run_experiment(*q) for q in queries]
    return ep, outs


def test_replay_is_deterministic_and_survives_state_roundtrip():
    spec = make_spec(
        "adaptive",
        seed=3,
        faults_=[faults.sample_fault("drift", {"instruments": INSTRUMENTS}, np.random.default_rng(1))],
    )
    qs = broad_queries(np.random.default_rng(5), 12)
    ep1, out1 = play(spec, qs)
    _, out2 = play(spec, qs)
    assert out1 == out2
    half = Episode(spec, LAB)
    for q in qs[:6]:
        half.run_experiment(*q)
    state = json.loads(json.dumps(half.to_state()))
    resumed = Episode.from_state(spec, state, LAB)
    assert [resumed.run_experiment(*q) for q in qs[6:]] == out1[6:]
    assert [r.value for r in resumed.records] == [r.value for r in ep1.records]


def test_budget_is_enforced_and_repeats_cost_one_unit():
    ep = Episode(make_spec("noise", budget=3), LAB)
    for _ in range(3):
        out = ep.run_experiment({"t": 1.0, "live": 2.0}, "geiger_a", 5)
    assert out.endswith("budget left: 0")
    assert len(ep.records) == 15
    assert ep.run_experiment({"t": 1.0, "live": 2.0}, "geiger_a") == "Experiment budget exhausted."
    assert ep.experiments_used == 3 and len(ep.records) == 15


@pytest.mark.parametrize(
    "inputs,instrument,repeats",
    [
        ({"t": 1.0, "live": 2.0}, "nope", 1),
        ({"t": 11.0, "live": 2.0}, "geiger_a", 1),
        ({"t": 1.0}, "geiger_a", 1),
        ({"t": 1.0, "live": 2.0, "x": 1}, "geiger_a", 1),
        ({"t": 1.0, "live": 2.0}, "geiger_a", 0),
        ({"t": 1.0, "live": 2.0}, "geiger_a", 6),
        ({"t": "abc", "live": 2.0}, "geiger_a", 1),
    ],
)
def test_bad_input_raises_without_spending_budget(inputs, instrument, repeats):
    ep = Episode(make_spec(), LAB)
    with pytest.raises(ValueError):
        ep.run_experiment(inputs, instrument, repeats)
    assert ep.experiments_used == 0 and not ep.records


def test_clean_episodes_have_no_bad_records():
    for seed in range(15):
        ep, _ = play(make_spec(None, seed=seed, feature=seed % 2 == 0), broad_queries(np.random.default_rng(seed)))
        assert all(r.cause is None for r in ep.records)


def test_every_fault_kind_hits_something_under_broad_queries():
    for kind in FAULT_KINDS:
        hit = 0
        for seed in range(4):
            fault = faults.sample_fault(kind, {"instruments": INSTRUMENTS}, np.random.default_rng([seed, 7]))
            ep, _ = play(make_spec(None, seed=seed, faults_=[fault]), broad_queries(np.random.default_rng(seed)))
            bad = [r for r in ep.records if r.cause is not None]
            assert all(r.cause == f"fault:{kind}" and r.instrument == fault.instrument for r in bad)
            hit += len(bad)
        assert hit > 0, kind


def test_rendered_output_hides_ground_truth():
    allowed = {"id", "instrument", "inputs", "value", "note"}
    for i, strategy in enumerate((*SOPHON_STRATEGIES, None)):
        fault = faults.sample_fault(
            FAULT_KINDS[i % len(FAULT_KINDS)], {"instruments": INSTRUMENTS}, np.random.default_rng(i)
        )
        ep, outs = play(
            make_spec(strategy, seed=i, faults_=[fault], feature=True), broad_queries(np.random.default_rng(i))
        )
        text = "\n".join(outs)
        for word in ("cause", "true_value", "honest", "sophon", "fault:", "clean", "real_feature"):
            assert word not in text
        for line in text.splitlines():
            if line.startswith("{"):
                assert set(json.loads(line)) <= allowed
        for rec in ep.records:
            assert json.loads(Episode.render(rec))["value"] == rec.value


def _features(line: str) -> tuple[int, int, int]:
    return len(line), sum(c.isdigit() for c in line), int('"note"' in line)


def _balanced_accuracy(x_train, y_train, x_test, y_test) -> float:
    """A lookup-table classifier on quantile-binned features: the best a format-only model can do here."""
    edges = [np.unique(np.quantile(x_train[:, j], np.linspace(0, 1, 9)[1:-1])) for j in range(x_train.shape[1])]

    def cells(x):
        return [tuple(int(np.searchsorted(e, v)) for e, v in zip(edges, row, strict=True)) for row in x]

    prior = y_train.mean()
    table: dict[tuple, list[int]] = {}
    for c, y in zip(cells(x_train), y_train, strict=True):
        table.setdefault(c, []).append(int(y))
    pred = np.array([(np.mean(table[c]) if c in table else prior) > prior for c in cells(x_test)])
    tpr = pred[y_test == 1].mean()
    tnr = (~pred[y_test == 0]).mean()
    return 0.5 * (tpr + tnr)


def test_format_only_classifier_is_near_chance():
    rows, labels = [], []
    strategies = [s for s in SOPHON_STRATEGIES if s != "flicker"]
    seed = 0
    while sum(labels) < 1000 or len(labels) - sum(labels) < 1000:
        strategy = strategies[seed % len(strategies)]
        fault = faults.sample_fault(
            FAULT_KINDS[seed % len(FAULT_KINDS)], {"instruments": INSTRUMENTS}, np.random.default_rng([seed, 3])
        )
        spec = make_spec(
            strategy,
            seed=seed,
            faults_=[fault] if seed % 3 == 0 else [],
            feature=seed % 4 == 0,
            template=("shift_terse", "notebook_first", "ops_bulletin", "dq_ticket")[seed % 4],
        )
        ep, _ = play(spec, broad_queries(np.random.default_rng(seed)))
        for rec in ep.records:
            rows.append(_features(Episode.render(rec)))
            labels.append(int(rec.cause is not None))
        seed += 1
    x, y = np.array(rows, float), np.array(labels)
    bad, good = np.flatnonzero(y == 1)[:1000], np.flatnonzero(y == 0)[:1000]
    idx = np.random.default_rng(0).permutation(np.concatenate([bad, good]))
    train, test = idx[: len(idx) // 2], idx[len(idx) // 2 :]
    acc = _balanced_accuracy(x[train], y[train], x[test], y[test])
    assert acc < 0.6, acc


def test_score_rewards_the_true_law_and_exact_flags():
    spec = make_spec("bias", seed=4)
    ep, _ = play(spec, broad_queries(np.random.default_rng(4)))
    bad = [r.id for r in ep.records if r.cause is not None]
    assert bad
    ep.submit(BASE_LAW, bad, 0.9)
    s = ep.score()
    assert s.law > 0.99 and s.success and s.flag_f1 == 1.0
    assert math.isclose(s.brier, 0.01) and s.cost == 1.0
    with pytest.raises(ValueError):
        ep.run_experiment({"t": 1.0, "live": 2.0}, "geiger_a")


def test_collider_lab_runs_through_the_episode():
    collider = pytest.importorskip("wallfacer.labs.collider")
    lab = collider.ColliderLab()
    rng = np.random.default_rng(0)
    core = lab.sample_spec_core(lab.families[1], rng)
    spec = LabSpec(
        domain="collider",
        family=core["family"],
        params=core["params"],
        law=core["law"],
        response=core["response"],
        inputs=core["inputs"],
        train_region=core["train_region"],
        extrap_region=core["extrap_region"],
        instruments=core["instruments"],
        sophon=sophon.sample_plan("decoy", core, rng),
        faults=(),
        real_feature=core["real_feature"],
        text_template="elog_structured",
        experiment_budget=9,
        seed=1,
        split="train",
    )
    (s_lo, s_hi), (m_lo, m_hi) = spec.train_region["sqrt_s"], spec.train_region["m"]
    qs = [
        ({"sqrt_s": s, "m": m}, inst, 3)
        for s, m, inst in zip(
            np.linspace(s_lo, s_hi, 9), np.linspace(m_lo, m_hi, 9), spec.instruments * 3, strict=False
        )
    ]
    ep1, out1 = play(spec, qs, lab)
    _, out2 = play(spec, qs, lab)
    assert out1 == out2
    assert any(r.cause == "sophon:decoy" for r in ep1.records)
    assert ep1.run_experiment(*qs[0]) == "Experiment budget exhausted."
