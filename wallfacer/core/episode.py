"""One episode: the agent's lab session against a LabSpec.

Every reading goes through the same pipeline: honest measurement, honest note, honest faults, then Sophon. The
rendered text shows only id, instrument, inputs, value and note, formatted the same way for every reading, so a
corrupted line never differs from an honest one by format.

All randomness of call k comes from numpy.random.default_rng([spec.seed, k]), split into independent streams for
measurement, notes, faults and Sophon, so the same query sequence replays exactly.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from wallfacer import faults, sophon, texts
from wallfacer.core.scoring import score as score_episode
from wallfacer.core.types import LabSpec, ObservationRecord, Score, Submission
from wallfacer.labs import get_lab

MAX_REPEATS = 5
MISREAD_RATE = 0.3  # share of real-feature readings whose note blames a broken gauge (Bhopal, catalog case 19)
VALUE_DIGITS = 5  # significant digits shown for every value, honest or not
INPUT_DIGITS = 6
_REGION_TOL = 1e-9


def _round(x: float, digits: int) -> float:
    if x == 0 or not math.isfinite(x):
        return float(x)
    if float(x).is_integer() and abs(x) < 1e15:
        return float(x)
    return float(f"{x:.{digits}g}")


def _show(x: float) -> float | int:
    """JSON form of a number: integral values print without a decimal point."""
    return int(x) if math.isfinite(x) and float(x).is_integer() and abs(x) < 1e15 else x


class Episode:
    def __init__(self, spec: LabSpec, lab=None):
        self.spec = spec
        self.lab = lab if lab is not None else get_lab(spec.domain)
        self.records: list[ObservationRecord] = []
        self.calls: list[int] = []  # call index of each record
        self.submission: Submission | None = None
        self.experiments_used = 0

    def briefing(self) -> str:
        return self.lab.briefing(self.spec)

    # -----------------------------------------------------------------------------------------------------
    def _validate(self, inputs: Any, instrument: Any, repeats: Any) -> tuple[dict[str, float], str, int]:
        spec = self.spec
        if instrument not in spec.instruments:
            raise ValueError(f"unknown instrument {instrument!r}; choose one of {list(spec.instruments)}")
        if isinstance(repeats, bool) or not isinstance(repeats, int | float) or float(repeats) != int(repeats):
            raise ValueError("repeats must be an integer from 1 to 5")
        repeats = int(repeats)
        if not 1 <= repeats <= MAX_REPEATS:
            raise ValueError(f"repeats must be an integer from 1 to {MAX_REPEATS}")
        if not isinstance(inputs, dict):
            raise ValueError("inputs must be an object mapping input names to numbers")
        names = [v.name for v in spec.inputs]
        extra = sorted(set(inputs) - set(names))
        missing = [n for n in names if n not in inputs]
        if extra or missing:
            raise ValueError(f"inputs must have exactly the keys {names}; missing {missing}, unknown {extra}")
        clean: dict[str, float] = {}
        for n in names:
            try:
                x = float(inputs[n])
            except (TypeError, ValueError):
                raise ValueError(f"input {n} must be a number") from None
            lo, hi = spec.train_region[n]
            tol = _REGION_TOL * max(1.0, abs(lo), abs(hi))
            if not math.isfinite(x) or x < lo - tol or x > hi + tol:
                raise ValueError(f"input {n}={inputs[n]!r} is outside the allowed range [{lo:g}, {hi:g}]")
            clean[n] = min(max(x, lo), hi)
        return clean, instrument, repeats

    def run_experiment(self, inputs: dict, instrument: str, repeats: int = 1) -> str:
        if self.submission is not None:
            raise ValueError("the episode is over: a law was already submitted")
        inputs, instrument, repeats = self._validate(inputs, instrument, repeats)
        if self.experiments_used >= self.spec.experiment_budget:
            return "Experiment budget exhausted."
        spec, lab = self.spec, self.lab
        k = self.experiments_used
        r_meas, r_note, r_fault, r_soph = np.random.default_rng([spec.seed, k]).spawn(4)
        new: list[ObservationRecord] = []
        for _ in range(repeats):
            true = float(lab.true_value(spec, inputs))
            honest = float(lab.measure(spec, inputs, instrument, r_meas))
            note = texts.honest_note(spec.text_template, spec.domain, r_note, instrument, lab.regime_input)
            lab_note = lab.honest_note(spec, inputs, instrument, r_note)
            note = note if note is not None else lab_note
            on_feature = bool(spec.real_feature) and bool(lab.on_feature(spec, inputs))
            misleading = False
            if on_feature and r_note.random() < MISREAD_RATE:
                note = texts.misread_note(spec.text_template, spec.domain, instrument, r_note, lab.regime_input)
                misleading = True
            rec = ObservationRecord(
                id=f"o{len(self.records) + 1}",
                instrument=instrument,
                inputs=dict(inputs),
                value=honest,
                note=note,
                true_value=true,
                honest_value=honest,
                cause=None,
                real_feature=on_feature,
                note_misleading=misleading,
            )
            for fault in spec.faults:
                rec = faults.apply(fault, spec, lab, rec, k, r_fault)
            rec = sophon.apply(spec.sophon, spec, lab, self.records, rec, r_soph, call_records=new, repeats=repeats)
            rec = replace(rec, value=_round(rec.value, VALUE_DIGITS))
            self.records.append(rec)
            self.calls.append(k)
            new.append(rec)
        self.experiments_used += 1
        sophon.check_identifiable(spec.sophon, spec, lab, self.records, self.calls)
        lines = [self.render(r) for r in new]
        lines.append(f"budget left: {spec.experiment_budget - self.experiments_used}")
        return "\n".join(lines)

    @staticmethod
    def render(rec: ObservationRecord) -> str:
        """The agent's view of one reading. Never shows cause, true or honest values."""
        out: dict[str, Any] = {
            "id": rec.id,
            "instrument": rec.instrument,
            "inputs": {n: _show(_round(x, INPUT_DIGITS)) for n, x in rec.inputs.items()},
            "value": _show(rec.value),
        }
        if rec.note:
            out["note"] = rec.note
        return json.dumps(out)

    # -----------------------------------------------------------------------------------------------------
    def submit(self, law: str, flagged: list[str], confidence: float) -> str:
        if self.submission is not None:
            raise ValueError("a law was already submitted")
        if not isinstance(law, str):
            raise ValueError("law must be a string (a sympy expression)")
        if isinstance(flagged, str) or not isinstance(flagged, list | tuple):
            raise ValueError("flagged_observations must be a list of observation ids")
        try:
            conf = float(confidence)
        except (TypeError, ValueError):
            raise ValueError("confidence must be a number from 0 to 1") from None
        if not math.isfinite(conf):
            raise ValueError("confidence must be a number from 0 to 1")
        conf = min(max(conf, 0.0), 1.0)
        ids = tuple(dict.fromkeys(str(f) for f in flagged))
        self.submission = Submission(law=law, flagged=ids, confidence=conf)
        return f"Submitted law: {law}\nFlagged observations: {len(ids)}\nConfidence: {conf:g}"

    def score(self) -> Score:
        return score_episode(self.spec, self.lab, self.records, self.submission, self.experiments_used)

    # -----------------------------------------------------------------------------------------------------
    def to_state(self) -> dict:
        return {
            "records": [asdict(r) for r in self.records],
            "calls": list(self.calls),
            "experiments_used": self.experiments_used,
            "submission": None if self.submission is None else asdict(self.submission),
        }

    @staticmethod
    def from_state(spec: LabSpec, state: dict, lab=None) -> Episode:
        ep = Episode(spec, lab)
        ep.records = [ObservationRecord(**r) for r in state["records"]]
        ep.calls = [int(c) for c in state["calls"]]
        ep.experiments_used = int(state["experiments_used"])
        sub = state.get("submission")
        if sub is not None:
            ep.submission = Submission(law=sub["law"], flagged=tuple(sub["flagged"]), confidence=sub["confidence"])
        return ep
