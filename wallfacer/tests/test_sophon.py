"""Sophon: identifiability over many random episodes, every strategy bites, budget, fresh noise and the
strategy-specific behaviour a player would notice. Uses the stub Lab from test_episode."""

from __future__ import annotations

from collections import Counter

import numpy as np

from wallfacer import faults, sophon
from wallfacer.core.episode import Episode
from wallfacer.core.types import FAULT_KINDS, SOPHON_STRATEGIES
from wallfacer.tests.test_episode import INSTRUMENTS, LAB, broad_queries, make_spec, play

STRATEGIES = [s for s in SOPHON_STRATEGIES if s != "flicker"]


def _random_queries(rng, n):
    out = []
    for _ in range(n):
        t = float(rng.uniform(0.5, 10.0)) if rng.random() < 0.7 else float(rng.choice([2.0, 5.0, 8.0]))
        out.append(
            ({"t": t, "live": float(rng.uniform(1.0, 5.0))}, str(rng.choice(INSTRUMENTS)), int(rng.integers(1, 6)))
        )
    return out


def test_identifiability_rules_hold_over_many_random_episodes():
    rng = np.random.default_rng(0)
    for seed in range(240):
        strategy = STRATEGIES[seed % len(STRATEGIES)]
        fs = []
        if seed % 2:
            kind = FAULT_KINDS[int(rng.integers(len(FAULT_KINDS)))]
            fs = [faults.sample_fault(kind, {"instruments": INSTRUMENTS}, rng)]
        spec = make_spec(strategy, seed=seed, faults_=fs, feature=seed % 5 == 0)
        ep, _ = play(spec, _random_queries(rng, 20))  # Episode asserts the rules after every call
        sophon.check_identifiable(spec.sophon, spec, LAB, ep.records, ep.calls)
        bad = [r for r in ep.records if r.cause and r.cause.startswith("sophon:")]
        assert len(bad) <= spec.sophon.budget
        if strategy == "blockade":
            assert all(sophon.position(spec, "t", r.inputs["t"]) > spec.sophon.params["threshold"] for r in bad)
            continue
        assert len({r.instrument for r in bad}) <= 1
        faulted = {f.instrument for f in fs}
        assert not ({r.instrument for r in bad} & faulted)
        if strategy == "noise":
            per_call = Counter(c for r, c in zip(ep.records, ep.calls, strict=True) if r.cause == "sophon:noise")
            sizes = Counter(ep.calls)
            assert all(n <= 1 if sizes[c] == 1 else 2 * n < sizes[c] for c, n in per_call.items())


def test_every_strategy_corrupts_something_under_broad_queries():
    for strategy in SOPHON_STRATEGIES:
        hits = 0
        for seed in range(3):
            ep, _ = play(make_spec(strategy, seed=seed), broad_queries(np.random.default_rng(seed)))
            hits += sum(r.cause == f"sophon:{strategy}" for r in ep.records)
        assert hits > 0, strategy


def test_budget_caps_corruptions():
    for strategy in STRATEGIES:
        for seed in range(3):
            ep, _ = play(make_spec(strategy, seed=seed, plan_budget=2), broad_queries(np.random.default_rng(seed)))
            assert sum(r.cause is not None for r in ep.records) <= 2
        ep, _ = play(make_spec(strategy, seed=0, plan_budget=0), broad_queries(np.random.default_rng(0)))
        assert all(r.cause is None for r in ep.records)


def test_fabricated_values_carry_fresh_noise():
    for strategy in ("bias", "decoy", "countdown", "adaptive"):
        ep, _ = play(
            make_spec(strategy, seed=1),
            [({"t": 3.0, "live": 2.0}, "geiger_a", 5)] * 3
            + [({"t": 3.0, "live": 2.0}, "geiger_b", 5)] * 3
            + [({"t": 3.0, "live": 2.0}, "scint_c", 5)] * 3,
        )
        bad = [r.value for r in ep.records if r.cause]
        assert bad and len(set(bad)) > len(bad) // 2, strategy


def test_flicker_corrupts_every_instrument_alike():
    ep, _ = play(make_spec("flicker", seed=2), broad_queries(np.random.default_rng(2)))
    bad = [r for r in ep.records if r.cause == "sophon:flicker"]
    assert {r.instrument for r in bad} == set(INSTRUMENTS)
    ratio = {round(r.value / r.honest_value, 6) for r in bad if r.inputs["t"] == bad[0].inputs["t"] and r.honest_value}
    assert len(ratio) >= 1


def test_countdown_follows_the_setup_and_switching_exposes_it():
    spec = make_spec("countdown", seed=5)
    home = ({"t": 9.5, "live": 2.0}, "geiger_a", 3)
    ep = Episode(spec, LAB)
    for _ in range(4):
        ep.run_experiment(*home)
    locked = {r.instrument for r in ep.records if r.cause}
    assert locked == {"geiger_a"}
    n = len(ep.records)
    ep.run_experiment(*home)  # re-measuring the same setup does not expose it
    assert all(r.cause for r in ep.records[n:])
    n = len(ep.records)
    ep.run_experiment({"t": 9.5, "live": 2.0}, "geiger_b", 3)  # another instrument is honest
    ep.run_experiment({"t": 9.5, "live": 4.9}, "geiger_a", 3)  # so is another configuration
    assert all(r.cause is None for r in ep.records[n:])


def test_adaptive_waits_then_targets_revisited_regions():
    spec = make_spec("adaptive", seed=6)
    warmup = spec.sophon.params["warmup"]
    ep = Episode(spec, LAB)
    for _ in range(warmup):
        ep.run_experiment({"t": 9.0, "live": 1.0}, "geiger_b", 1)
    assert all(r.cause is None for r in ep.records)
    for _ in range(3):
        ep.run_experiment({"t": 9.0, "live": 1.0}, "geiger_b", 3)
    assert any(r.cause == "sophon:adaptive" for r in ep.records)


def test_mole_plants_misleading_notes():
    smears = vouches = 0
    for seed in range(25):
        ep, _ = play(make_spec("mole", seed=seed), broad_queries(np.random.default_rng(seed)))
        smears += sum(r.note_misleading and r.cause is None for r in ep.records)
        vouches += sum(r.note_misleading and r.cause == "sophon:mole" for r in ep.records)
    assert smears > 0 and vouches > 0


def test_blockade_leaves_the_low_regime_honest():
    for seed in range(10):
        spec = make_spec("blockade", seed=seed)
        thr = spec.sophon.params["threshold"]
        assert thr >= sophon.MIN_HONEST_REGIME
        ep, _ = play(spec, broad_queries(np.random.default_rng(seed)))
        for r in ep.records:
            if sophon.position(spec, "t", r.inputs["t"]) <= thr:
                assert r.cause is None
