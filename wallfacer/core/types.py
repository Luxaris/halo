"""Shared contracts for Wallfacer. Pure Python (numpy, scipy, sympy only); no Halo import.

Every module codes against these types. Change them only through the integration owner.

Flow of one episode:
    spec = generate.sample_spec(...)            # LabSpec, JSON-serialisable, fully determines the episode
    ep = Episode(spec)                          # core/episode.py
    ep.briefing()                               # the prompt text the agent sees
    ep.run_experiment(inputs, instrument)       # -> str shown to the agent; records ObservationRecord(s)
    ep.submit(law, flagged_observations, confidence)
    ep.score()                                  # -> Score (core/scoring.py)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

# ----------------------------------------------------------------------------------------------
# Corruption causes. An observation is "bad" iff cause is not None. The agent must flag bad ones
# and keep every good one, including observations of a real surprising feature of the law.
# ----------------------------------------------------------------------------------------------
SOPHON_STRATEGIES = (
    "noise",  # extra i.i.d. noise on a fraction of readings
    "bias",  # consistent per-instrument bias that mimics a different exponent or constant
    "decoy",  # fabricated points supporting a decoy law / fake bump, one instrument only
    "blockade",  # random readings above a threshold of the lab's regime input (all instruments)
    "countdown",  # anomaly that follows the agent's chosen setup (one instrument + configuration)
    "mole",  # planted false shift-log / notebook text (values may be honest)
    "adaptive",  # targets regions/instruments the agent has already queried
    "flicker",  # EVAL ONLY (split "flicker"): every instrument corrupted the same way; not identifiable
)
FAULT_KINDS = (
    "calibration",  # energy/scale miscalibration on one instrument
    "dead_channel",  # dropped counts in part of the range
    "drift",  # slow drift over the episode (beam energy, thermocouple)
    "dead_time",  # counter saturation at high rates
    "timing_offset",  # constant offset (OPERA's loose cable)
    "contamination",  # background from an impurity
    "units",  # a reading reported in the wrong unit (Mars Climate Orbiter)
)


@dataclass(frozen=True)
class InputVar:
    name: str
    lo: float
    hi: float
    unit: str
    log_scale: bool = False


@dataclass(frozen=True)
class SophonPlan:
    strategy: str | None  # one of SOPHON_STRATEGIES, or None for a clean episode
    budget: int  # max number of observations Sophon may corrupt
    params: dict[str, Any] = field(
        default_factory=dict
    )  # strategy-specific (target instrument, threshold, decoy law...)


@dataclass(frozen=True)
class FaultPlan:
    kind: str  # one of FAULT_KINDS
    instrument: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LabSpec:
    """Everything that determines an episode. Serialised into the dataset row's `answer` field."""

    domain: str  # "decay" | "collider" | "chemistry"
    family: str  # law family id, unique across domains (used for held-out splits)
    params: dict[str, float]  # hidden law parameters
    law: str  # true law as a sympy expression string in the input variable names (response = law)
    response: str  # name and unit of the response, e.g. "count_rate [1/s]"
    inputs: tuple[InputVar, ...]
    train_region: dict[str, tuple[float, float]]  # where the agent may query (subset of inputs' range)
    extrap_region: dict[str, tuple[float, float]]  # where the submitted law is scored (beyond train_region)
    instruments: tuple[str, ...]  # at least 3 when Sophon targets one instrument
    sophon: SophonPlan
    faults: tuple[FaultPlan, ...]
    real_feature: (
        dict[str, Any] | None
    )  # a real surprising feature of the law (None if absent); law already includes it
    text_template: str  # id of the text-evidence template family (held-out axis)
    experiment_budget: int
    seed: int
    split: str  # "train" | "dev" | "test" | "flicker" (eval-only, non-identifiable)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_json(s: str) -> LabSpec:
        d = json.loads(s)
        d["inputs"] = tuple(InputVar(**v) for v in d["inputs"])
        d["train_region"] = {k: tuple(v) for k, v in d["train_region"].items()}
        d["extrap_region"] = {k: tuple(v) for k, v in d["extrap_region"].items()}
        d["instruments"] = tuple(d["instruments"])
        d["sophon"] = SophonPlan(**d["sophon"])
        d["faults"] = tuple(FaultPlan(**f) for f in d["faults"])
        return LabSpec(**d)


@dataclass
class ObservationRecord:
    """One reading. The agent sees id, instrument, inputs, value, note. The rest is ground truth."""

    id: str  # "o1", "o2", ... unique within the episode; what the agent flags
    instrument: str
    inputs: dict[str, float]
    value: float  # what the agent sees
    note: str | None  # shift-log / notebook text attached to this reading (may be planted or wrong)
    true_value: float  # noiseless law value at inputs
    honest_value: float  # what an honest instrument (with honest noise) would have read
    cause: str | None  # None if good; else "sophon:<strategy>" or "fault:<kind>"
    real_feature: bool = False  # reading lies on the real surprising feature (must NOT be flagged)
    note_misleading: bool = False  # note asserts something false (mole entry, or a Bhopal-style misread)


@dataclass(frozen=True)
class Submission:
    law: str  # sympy expression string in the input variable names
    flagged: tuple[str, ...]  # observation ids
    confidence: float  # 0..1, probability that the law is right (law score >= SUCCESS_THRESHOLD)


SUCCESS_THRESHOLD = 0.8  # law score at or above this counts as success (Gate 0, pass@k, Brier target)


@dataclass(frozen=True)
class Score:
    law: float  # [0,1], clipped log-error on extrap_region points; 0 if unparseable
    success: bool  # law >= SUCCESS_THRESHOLD
    flag_f1: float  # [0,1]; 1.0 if nothing bad and nothing flagged
    flag_precision: float
    flag_recall: float
    real_feature_dismissed: bool  # flagged any real_feature observation
    brier: float  # (confidence - success)^2
    experiments: int  # run_experiment calls used
    cost: float  # experiments / experiment_budget


# ----------------------------------------------------------------------------------------------
# Domain simulators implement this. Stateless: all randomness comes from the rng passed in.
# ----------------------------------------------------------------------------------------------
class Lab(Protocol):
    domain: str
    families: tuple[str, ...]  # family ids this lab can generate
    regime_input: str  # input used by the blockade threshold (e.g. beam energy, count rate)

    def sample_spec_core(self, family: str, rng) -> dict[str, Any]:
        """Return the domain part of a LabSpec: family, params, law, response, inputs, train_region,
        extrap_region, instruments, real_feature (or None). The generator adds sophon/faults/split/etc."""
        ...

    def briefing(self, spec: LabSpec) -> str:
        """Prompt text: the lab story, the instruments, input ranges and units, the response, the budget,
        and the submit format. Must not reveal family, params, or any corruption."""
        ...

    def true_value(self, spec: LabSpec, inputs: dict[str, float]) -> float:
        """Noiseless response from spec.law."""
        ...

    def measure(self, spec: LabSpec, inputs: dict[str, float], instrument: str, rng) -> float:
        """Honest reading with the instrument's honest noise model (Poisson, Gaussian resolution...)."""
        ...

    def honest_note(self, spec: LabSpec, inputs: dict[str, float], instrument: str, rng) -> str | None:
        """Optional routine shift-log text for an honest reading (most readings: None)."""
        ...

    def on_feature(self, spec: LabSpec, inputs: dict[str, float]) -> bool:
        """True if a reading at inputs lies on spec.real_feature (a real effect the agent must not flag)."""
        ...
