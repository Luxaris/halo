"""Tests for wallfacer.generate: held-out splits, determinism, mix, leak check and spec round-trip.

Modules that do not exist yet are replaced by small stubs before wallfacer.generate is imported. The oracle
(baseline.oracle_recovers) is always replaced by a cheap deterministic rule so the tests run in seconds.
"""

import importlib
import importlib.util
import json
import sys
import types
from collections import Counter
from functools import cache

import numpy as np
import pytest

from wallfacer.core.types import FaultPlan, InputVar, LabSpec, SophonPlan
from wallfacer.labs import get_lab


class _StubLab:
    regime_input = "t"

    def __init__(self, domain):
        self.domain = domain
        self.families = tuple(f"{domain}_{k}" for k in "abcde")

    def sample_spec_core(self, family, rng):
        a, tau = float(rng.uniform(10, 100)), float(rng.uniform(1, 50))
        hi = float(rng.uniform(20, 80))
        feature = {"kind": "bump", "at": float(rng.uniform(1, hi))} if rng.random() < 0.3 else None
        return {
            "family": family,
            "params": {"a": a, "tau": tau},
            "law": f"{a!r}*exp(-t/{tau!r})",
            "response": "count_rate [1/s]",
            "inputs": (InputVar("t", 0.0, 2 * hi, "s"),),
            "train_region": {"t": (0.0, hi)},
            "extrap_region": {"t": (hi, 2 * hi)},
            "instruments": ("A", "B", "C"),
            "real_feature": feature,
        }

    def briefing(self, spec):
        lo, hi = spec.train_region["t"]
        return (
            f"Radiochemistry lab, run {spec.seed % 100003}. You may count between t={lo:.3f} s and t={hi:.3f} s "
            f"with counters {', '.join(spec.instruments)}. Source strength label {spec.params['a']:.4f}. "
            f"Budget {spec.experiment_budget} experiments."
        )


class _StubEpisode:
    def __init__(self, spec):
        self.spec = spec

    def briefing(self):
        return get_lab(self.spec.domain).briefing(self.spec)


def _stub_modules():
    stubs = {}
    for domain, cls in (("decay", "DecayLab"), ("collider", "ColliderLab")):
        mod = types.ModuleType(f"wallfacer.labs.{domain}")
        setattr(mod, cls, lambda d=domain: _StubLab(d))
        stubs[f"wallfacer.labs.{domain}"] = mod
    sophon = types.ModuleType("wallfacer.sophon")
    sophon.sample_plan = lambda strategy, core, rng: SophonPlan(
        strategy, 0 if strategy is None else int(rng.integers(2, 6)), {"instrument": core["instruments"][0]}
    )
    stubs["wallfacer.sophon"] = sophon
    faults = types.ModuleType("wallfacer.faults")
    faults.sample_fault = lambda kind, core, rng: FaultPlan(kind, core["instruments"][1], {"k": rng.uniform(0.9, 1.1)})
    stubs["wallfacer.faults"] = faults
    texts = types.ModuleType("wallfacer.texts")
    texts.TEMPLATES = {
        t: {"story_cases": [1]} for t in ("shift_a", "shift_b", "notebook_a", "notebook_b", "ops_a", "ops_b")
    }
    stubs["wallfacer.texts"] = texts
    baseline = types.ModuleType("wallfacer.baseline")
    baseline.oracle_recovers = lambda spec: True
    stubs["wallfacer.baseline"] = baseline
    episode = types.ModuleType("wallfacer.core.episode")
    episode.Episode = _StubEpisode
    stubs["wallfacer.core.episode"] = episode
    used = []
    for name, mod in stubs.items():
        if importlib.util.find_spec(name) is None:
            sys.modules[name] = mod
            parent, _, child = name.rpartition(".")
            setattr(importlib.import_module(parent), child, mod)
            used.append(name)
    return used


STUBBED = _stub_modules()
generate = importlib.import_module("wallfacer.generate")


def _oracle(spec):
    """Cheap deterministic stand-in for the oracle: rejects about one spec in seven."""
    return spec.seed % 7 != 3


@pytest.fixture(autouse=True)
def cheap_oracle(monkeypatch):
    monkeypatch.setattr(generate.baseline, "oracle_recovers", _oracle)


def _specs(rows):
    return [LabSpec.from_json(r["answer"]) for r in rows]


def test_holdout_axes_disjoint_and_sized():
    h = generate.HOLDOUT
    train = h["train"]
    for split in ("dev", "test", "flicker"):
        for axis in ("sophon", "fault", "template"):
            assert not set(h[split][axis]) & set(train[axis]), (split, axis)
        for domain, fams in h[split]["family"].items():
            assert not set(fams) & set(train["family"][domain]), (split, domain)
    for domain in h["dev"]["family"]:
        assert len(h["dev"]["family"][domain]) == 1 and len(h["test"]["family"][domain]) == 1
        assert h["dev"]["family"][domain] != h["test"]["family"][domain]
    assert set(train["sophon"]) == {"noise", "bias", "decoy", "blockade", "mole"}
    assert h["dev"]["sophon"] == ("countdown",) and set(h["test"]["sophon"]) == {"adaptive", "countdown"}
    assert {"timing_offset", "units"} <= set(h["test"]["fault"]) and len(h["dev"]["fault"]) == 1
    assert not set(h["dev"]["fault"]) & set(h["test"]["fault"])
    n_tpl = len(generate.texts.TEMPLATES)
    assert (len(train["template"]), len(h["dev"]["template"]), len(h["test"]["template"])) == (n_tpl - 2, 1, 1)


@cache
def _rows(split):
    """Row sets shared by several tests (built once, under the cheap oracle): 40 train rows, 20 dev or test rows."""
    return generate.build_rows(split, 40 if split == "train" else 20, 1)


def test_rows_deterministic_per_seed():
    a = generate.build_rows("train", 12, 5)
    assert a == generate.build_rows("train", 12, 5)
    assert [r["answer"] for r in a] != [r["answer"] for r in generate.build_rows("train", 12, 6)]
    # Flicker skips the oracle, so the worker processes need no patched oracle.
    assert generate.build_rows("flicker", 4, 2, workers=2) == generate.build_rows("flicker", 4, 2)


def test_train_rows_never_use_held_out_values():
    h = generate.HOLDOUT
    held = {axis: set() for axis in ("family", "sophon", "fault", "template")}
    for split in ("dev", "test", "flicker"):
        for axis in ("sophon", "fault", "template"):
            held[axis] |= set(h[split][axis])
        for fams in h[split]["family"].values():
            held["family"] |= set(fams)
    for s in _specs(_rows("train")):
        assert s.family not in held["family"]
        assert s.sophon.strategy not in held["sophon"]
        assert not {f.kind for f in s.faults} & held["fault"]
        assert s.text_template not in held["template"]


def test_sample_spec_refuses_held_out_values():
    rng = np.random.default_rng(0)
    h = generate.HOLDOUT
    domain = next(iter(h["train"]["family"]))
    train_family = h["train"]["family"][domain][0]
    with pytest.raises(ValueError):
        generate.sample_spec(domain, h["test"]["family"][domain][0], "train", rng)
    with pytest.raises(ValueError):
        generate.sample_spec(domain, train_family, "train", rng, strategy="adaptive")
    with pytest.raises(ValueError):
        generate.sample_spec(domain, train_family, "train", rng, strategy="noise", fault_kind="units")
    with pytest.raises(ValueError):
        generate.sample_spec(domain, train_family, "train", rng, template=h["test"]["template"][0])


def test_dev_and_test_rows_use_disjoint_families_and_seed_streams():
    dev, test, train = (_specs(_rows(s)) for s in ("dev", "test", "train"))
    assert not {s.family for s in dev} & {s.family for s in test}
    seeds = [{s.seed for s in specs} for specs in (dev, test, train)]
    assert not (seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2])


def test_mix_proportions():
    specs = _specs(_rows("train"))
    n = len(specs)
    clean = [s for s in specs if s.sophon.strategy is None and not s.faults]
    assert abs(len(clean) / n - 0.25) <= 0.03
    assert abs(sum(bool(s.faults) for s in specs) / n - 0.30) <= 0.03
    feature = sum(s.real_feature is not None for s in specs) / n
    assert 0.20 <= feature <= 0.30
    assert {s.domain for s in specs} == set(generate.HOLDOUT["train"]["family"])
    for domain in {s.domain for s in specs}:
        counts = Counter(s.sophon.strategy for s in specs if s.domain == domain and s.sophon.strategy is not None)
        assert set(counts) == set(generate.domain_strategies("train", domain)), (domain, counts)
        assert max(counts.values()) - min(counts.values()) <= 2, (domain, counts)
    assert generate.domain_strategies("train", "decay") == ("noise", "bias", "decoy", "mole")
    assert "blockade" in generate.domain_strategies("train", "collider")


def test_value_corruption_on_fewer_than_half_the_instruments():
    for split in ("train", "dev", "test"):
        specs = _specs(_rows(split))
        assert any(s.faults for s in specs), split
        for s in specs:
            bad = {f.instrument for f in s.faults} | (
                {"sophon"} if s.sophon.strategy in generate.VALUE_TARGETED else set()
            )
            assert 2 * len(bad) < len(s.instruments), (split, s.sophon.strategy, s.faults)
    h = generate.HOLDOUT["train"]
    domain = "collider"
    with pytest.raises(ValueError, match="instruments"):
        generate.sample_spec(
            domain,
            h["family"][domain][0],
            "train",
            np.random.default_rng(0),
            strategy="bias",
            fault_kind="calibration",
        )
    spec = generate.sample_spec(
        domain,
        h["family"][domain][0],
        "train",
        np.random.default_rng(0),
        strategy="blockade",
        fault_kind="calibration",
    )
    assert spec.faults and spec.sophon.strategy == "blockade"
    with pytest.raises(ValueError, match="domain"):
        generate.sample_spec("decay", h["family"]["decay"][0], "train", np.random.default_rng(0), strategy="blockade")


def test_oracle_drops_outside_flicker_only(monkeypatch):
    for s in _specs(_rows("test")):
        assert _oracle(s)

    def boom(spec):
        raise AssertionError("flicker must not call the oracle")

    monkeypatch.setattr(generate.baseline, "oracle_recovers", boom)
    flicker = _specs(generate.build_rows("flicker", 10, 4))
    assert all(s.sophon.strategy == "flicker" and s.split == "flicker" for s in flicker)


def test_leak_check_clean_across_splits_and_catches_copies():
    rows = {s: _rows(s) for s in ("train", "dev", "test")}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        report = generate.leak_check(rows[a], rows[b])
        assert report["leaked_prompts"] == report["shared_params"] == report["shared_seeds"] == 0, (a, b, report)
    copied = generate.leak_check(rows["train"], rows["train"][:3])
    assert copied["identical_prompts"] == 3 and copied["shared_params"] == copied["shared_seeds"] == 3
    assert copied["leaked_prompts"] >= 3


def test_cross_split_prompt_gate():
    """Hard gate a judge's near-duplicate check would apply: train prompts vs dev and test prompts."""
    train = _rows("train")
    for split in ("dev", "test"):
        gate = generate.cross_split_gate(train, _rows(split))
        assert gate["passed"], (split, gate)


def test_cross_split_gate_catches_copies():
    rows = _rows("train")
    gate = generate.cross_split_gate(rows, rows[:2])
    assert not gate["passed"] and gate["identical_prompts"] == 2 and gate["max_jaccard"] == 1.0


def test_answers_round_trip_and_rows_have_contract_keys():
    for split, rows in (("train", _rows("train")[:8]), ("flicker", generate.build_rows("flicker", 8, 3))):
        for row in rows:
            assert set(row) == {"prompt", "answer", "domain", "family", "sophon", "split"}
            spec = LabSpec.from_json(row["answer"])
            assert spec.to_json() == row["answer"]
            assert json.loads(row["answer"])["split"] == split == row["split"]
            assert row["sophon"] == generate.sophon_label(spec)


def test_cli_writes_jsonl_and_stats(tmp_path):
    out = tmp_path / "dev.jsonl"
    assert generate.main(["--split", "dev", "--n", "6", "--seed", "2", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 6
    table = generate.stats(rows)
    assert "[dev] n=6" in table and "countdown" in table
