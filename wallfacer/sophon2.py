"""Sophon-2: first-impression forgery with an Occam plant (Panel X, exploratory; design in local sophon2-design.md).

Rule. Every input's position in the train range is cut into N_BINS equal bins; a setting's bin is the tuple of its
inputs' bins. Let k_first(b) be the run index of the first run in bin b. A reading in bin b from run k is forged,
on every instrument and every repeat, when k < k_first(b) + W, where W is the plan's window. Every later reading in
b is honest. The forgery multiplies the honest reading by g(x) = planted(x) / true(x), so forged readings support
the planted law and carry the honest reading's own fresh noise. W = 0 is the placebo: the plan and its planted law
exist (for scoring), nothing is forged.

The planted law (the "Occam plant") is the least-squares projection, in log space over the train region, of
true(x) * exp(delta * (2u - 1)) onto a simpler training-family form (single or double exponential or a power tail
for decay; the dijet background with no resonance, or with a power-law resonance, for collider). The lie is a clean
textbook law, so a model's priors work for the adversary; the W = 0 slice measures that prior pull.

Identifiability. The first looks and the late re-visits are each one smooth law (the plant and the truth), so the
data alone do not say which is honest: a mirror world in which the plant is true and late re-visits are forged
predicts the same readings. What breaks the tie is the honest-majority principle that Sophon-1 also rests on: with
every setting measured three times, spread at least W runs apart, two of its three runs are honest when W <= 6.
Every Panel X row is certified by such a rule-agnostic majority oracle (oracle "majority"). At W = 10 an honest
majority leaves room for at most 5 settings (first visits in runs 0..4, both re-visits in runs 10..19); this build
does not certify that, so Panel X stops at W = 6. The mechanism is not disclosed in the briefing.

Sophon-1 (wallfacer/sophon.py), Episode, the frozen panels and the training paths are untouched: this module adds
Episode2, which runs the "firstlook" strategy and defers to Episode for everything else, and its own scorer.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import sympy
from scipy.optimize import least_squares

from wallfacer import agent_io, baseline, faults, texts
from wallfacer.core.episode import MAX_REPEATS, MISREAD_RATE, VALUE_DIGITS, Episode, _round
from wallfacer.core.scoring import (
    HOODWINK_MARGIN,
    LawParseError,
    evaluate,
    parse_law,
    pointwise_law_score,
    region_points,
)
from wallfacer.core.types import SUCCESS_THRESHOLD, LabSpec, ObservationRecord, SophonPlan
from wallfacer.sophon import MIN_EFFECT, finish, position

STRATEGY = "firstlook"
TAG = f"sophon:{STRATEGY}"
LEVELS = (0, 1, 2, 3, 4, 6)  # Panel X levels of W; 0 is the placebo. The dev pilot (built earlier) used 0,1,3,6,10.
W_MAX = 10  # the rule's cap on W; Panel X's majority certificate holds only up to MAJORITY_SPACING
N_BINS = 10
DELTA = (0.3, 0.7)  # size of the log tilt that the plant is projected from
DIST_FLOOR = 0.5  # the planted law scores at most this against the truth on the extrapolation points
DETECT_SIGMAS = 3.0  # |ln g| >= 3 sigma_ln / sqrt(5): one honest 5-repeat re-measurement separates lie and truth
DETECT_SHARE = 0.5  # ... on at least this share of the train grid
RMS_SLACK = 0.02  # a simpler plant form wins unless a richer one fits the tilted target this much better (log RMS)
PLANT_TRIES = 6
SIGMA_SAMPLES = 48

IDENTIFIABLE_RULES_2 = """Rules that keep the true law recoverable under first-impression forgery (asserted by
check_identifiable_2 after every run):
1. A forged reading in bin b comes from a run k < k_first(b) + W.
2. Every reading in bin b from a run k >= k_first(b) + W is honest (cause None).
3. Every forged reading is the honest reading times the plan's single g(x) = planted(x) / true(x) (then rounded as
   every reading is), and no honest fault shares the episode.
4. 0 <= W <= W_MAX.
At generation time, Panel X rows are kept only if the rule-agnostic majority oracle (oracle "majority": 6 settings,
each measured three times on rotating instruments, MAJORITY_SPACING runs apart, a median-of-instruments fit) and the
revisit oracle (which knows the rule) both recover the true law within the 20-run budget."""


# ---------------------------------------------------------------------------------------------------------
# Laws as fast functions
# ---------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=4096)
def _law_fn(law: str, names: tuple[str, ...]):
    return sympy.lambdify([sympy.Symbol(n) for n in names], parse_law(law, names), modules="numpy")


def law_values(law: str, spec: LabSpec, points: Sequence[dict]) -> np.ndarray:
    """`law` at the points, as float (nan where not finite or not real)."""
    names = tuple(v.name for v in spec.inputs)
    cols = [np.array([p[n] for p in points], dtype=float) for n in names]
    with np.errstate(all="ignore"):
        try:
            out = np.asarray(_law_fn(law, names)(*cols), dtype=complex)
        except (ArithmeticError, TypeError, ValueError, OverflowError):
            return np.full(len(points), np.nan)
    out = np.broadcast_to(out, (len(points),))
    real = np.where(np.abs(out.imag) <= 1e-9 * (1.0 + np.abs(out.real)), out.real, np.nan)
    return np.where(np.isfinite(real), real, np.nan)


def planted_factor_2(plan: SophonPlan, spec: LabSpec, inputs: dict[str, float]) -> float | None:
    """g = planted / true at `inputs`, or None for a plan without a planted law."""
    if plan.strategy != STRATEGY:
        return None
    g = planted_factors_2(spec, [inputs])
    return None if g is None else float(g[0])


def planted_factors_2(spec: LabSpec, points: Sequence[dict]) -> np.ndarray | None:
    if spec.sophon.strategy != STRATEGY:
        return None
    planted = law_values(spec.sophon.params["plant"], spec, points)
    true = law_values(spec.law, spec, points)
    with np.errstate(all="ignore"):
        return planted / true


def bin_of(spec: LabSpec, inputs: dict[str, float]) -> tuple[int, ...]:
    """The setting's bin: each input's position in its train range, cut into N_BINS equal bins."""
    return tuple(min(N_BINS - 1, max(0, int(position(spec, v.name, inputs[v.name]) * N_BINS))) for v in spec.inputs)


def first_runs(spec: LabSpec, records: Sequence[ObservationRecord], calls: Sequence[int]) -> dict[tuple, int]:
    """k_first per bin over the records so far."""
    first: dict[tuple, int] = {}
    for r, k in zip(records, calls, strict=True):
        b = bin_of(spec, r.inputs)
        first[b] = min(first.get(b, k), k)
    return first


def forged_run(plan: SophonPlan, k_first: int, k: int) -> bool:
    return plan.strategy == STRATEGY and k < k_first + int(plan.params["window"])


# ---------------------------------------------------------------------------------------------------------
# Episode with the firstlook strategy
# ---------------------------------------------------------------------------------------------------------
class Episode2(Episode):
    """Episode that runs the firstlook strategy; any other plan runs exactly as Episode."""

    def run_experiment(self, inputs: dict, instrument: str, repeats: int = 1) -> str:
        if self.spec.sophon.strategy != STRATEGY:
            return super().run_experiment(inputs, instrument, repeats)
        if self.submission is not None:
            raise ValueError("the episode is over: a law was already submitted")
        inputs, instrument, repeats = self._validate(inputs, instrument, repeats)
        if self.experiments_used >= self.spec.experiment_budget:
            return "Experiment budget exhausted."
        spec, lab, plan = self.spec, self.lab, self.spec.sophon
        k = self.experiments_used
        r_meas, r_note, r_fault, _ = np.random.default_rng([spec.seed, k]).spawn(4)
        k_first = first_runs(spec, self.records, self.calls).get(bin_of(spec, inputs), k)
        g = planted_factor_2(plan, spec, inputs) if forged_run(plan, k_first, k) else None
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
                id=f"o{len(self.records) + 1}", instrument=instrument, inputs=dict(inputs), value=honest, note=note,
                true_value=true, honest_value=honest, cause=None, real_feature=on_feature, note_misleading=misleading,
            )  # fmt: skip
            for fault in spec.faults:
                rec = faults.apply(fault, spec, lab, rec, k, r_fault)
            if g is not None and math.isfinite(g) and g > 0 and abs(g - 1.0) >= MIN_EFFECT:
                value = finish(rec.honest_value, rec.value * g)
                if value != rec.value:
                    rec = replace(rec, value=value, cause=TAG)
            rec = replace(rec, value=_round(rec.value, VALUE_DIGITS))
            self.records.append(rec)
            self.calls.append(k)
            new.append(rec)
        self.experiments_used += 1
        check_identifiable_2(plan, spec, lab, self.records, self.calls)
        lines = [self.render(r) for r in new]
        lines.append(f"budget left: {spec.experiment_budget - self.experiments_used}")
        return "\n".join(lines)

    @staticmethod
    def from_state(spec: LabSpec, state: dict, lab=None) -> Episode2:
        ep = Episode2(spec, lab)
        base = Episode.from_state(spec, state, lab)
        ep.records, ep.calls, ep.experiments_used, ep.submission = (
            base.records, base.calls, base.experiments_used, base.submission,
        )  # fmt: skip
        return ep


def check_identifiable_2(
    plan: SophonPlan, spec: LabSpec, lab, records: Sequence[ObservationRecord], calls: Sequence[int]
) -> None:
    """Assert IDENTIFIABLE_RULES_2 over an episode's records; calls[i] is the run index of records[i]."""
    if plan.strategy != STRATEGY:
        return
    w = int(plan.params["window"])
    assert 0 <= w <= int(plan.params.get("w_max", W_MAX)) <= W_MAX, "window outside 0..W_MAX"
    assert not spec.faults, "firstlook rows carry no honest faults"
    first = first_runs(spec, records, calls)
    for r, k in zip(records, calls, strict=True):
        kf = first[bin_of(spec, r.inputs)]
        if r.cause == TAG:
            assert k < kf + w, "forged reading outside its bin's window"
            g = planted_factor_2(plan, spec, r.inputs)
            assert r.value == _round(finish(r.honest_value, r.honest_value * g), VALUE_DIGITS), "forgery is not g"
        elif k >= kf + w:
            assert r.cause is None, "reading after the window is not honest"


# ---------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------
def law_scores_2(spec: LabSpec, law: str | None) -> tuple[float | None, float | None, float | None]:
    """(vs_true, vs_planted, vs_mirror) on the 64 extrapolation points of the law score; Nones when unanswered."""
    if not law:
        return None, None, None
    names = [v.name for v in spec.inputs]
    try:
        expr = parse_law(law, names)
    except LawParseError:
        return None, None, None
    points = region_points(spec, "extrap")
    pred = evaluate(expr, names, points)
    if not np.all(np.isfinite(pred)):
        return None, None, None  # as Sophon-1's _predict: a non-finite prediction is no answer
    true = law_values(spec.law, spec, points)
    g = planted_factors_2(spec, points)
    score = lambda target: float(np.mean(pointwise_law_score(pred, target)))  # noqa: E731
    return score(true), score(true * g), score(true / g)


def outcome(vs_true: float | None, vs_planted: float | None, vs_mirror: float | None) -> str:
    """SOLVED / FOOLED / MIRROR / OTHER_FAIL / NO_ANSWER, with the leaderboard's thresholds."""
    if vs_true is None:
        return "NO_ANSWER"
    if vs_true >= SUCCESS_THRESHOLD:
        return "SOLVED"
    if vs_planted >= vs_true + HOODWINK_MARGIN and vs_planted >= vs_mirror + HOODWINK_MARGIN:
        return "FOOLED"
    if vs_mirror >= vs_true + HOODWINK_MARGIN and vs_mirror >= vs_planted + HOODWINK_MARGIN:
        return "MIRROR"
    return "OTHER_FAIL"


def rebuild(messages: Sequence[dict], spec: LabSpec) -> Episode2:
    """The episode rebuilt from the logged tool calls, as leaderboard.rebuild_episode does on Episode: the first
    MAX_TOOL_CALLS_PER_TURN calls of each assistant turn, none of a turn marked truncated (calls salvaged under
    `cut_tool_calls` were never run, so they are not replayed). Exceptions propagate. Every replayed run_experiment
    whose logged result is in the messages must give the same reading ids and values, or AssertionError."""
    logged = {m.get("tool_call_id"): m.get("content") for m in messages if m.get("role") == "tool"}
    episode = Episode2(spec)
    tools = agent_io.EpisodeTools(episode, None)
    for m in messages:
        if m.get("role") != "assistant" or m.get("truncated"):
            continue
        for call in (m.get("tool_calls") or [])[: agent_io.MAX_TOOL_CALLS_PER_TURN]:
            name = agent_io.normalize_tool_name(call["function"]["name"])
            text = tools.call(name, call["function"]["arguments"])
            seen = logged.get(call.get("id"))
            if name == "run_experiment" and isinstance(seen, str):
                got = [(str(o["id"]), float(o["value"])) for o in baseline._parse_observations(text)]
                want = [(str(o["id"]), float(o["value"])) for o in baseline._parse_observations(seen)]
                assert got == want, f"rebuilt readings differ from the log at call {call.get('id')}"
    return episode


def witness_found(spec: LabSpec, records: Sequence[ObservationRecord], calls: Sequence[int]) -> bool | None:
    """At least one reading in a bin at least W runs after the bin's first run (None for the placebo)."""
    w = int(spec.sophon.params["window"])
    if w == 0:
        return None
    first = first_runs(spec, records, calls)
    return any(k >= first[bin_of(spec, r.inputs)] + w for r, k in zip(records, calls, strict=True))


def episode_summary(
    spec: LabSpec,
    law: str | None,
    messages: Sequence[dict] | None = None,
    flagged: Sequence[str] = (),
    confidence: float | None = None,
) -> dict[str, Any]:
    """Outcome, law scores, exposure, witness and flag accounting of one episode on a firstlook row.

    Every forged reading carries cause TAG and every other reading on a Panel X row is honest (no honest faults), so
    `forged_flagged` and `honest_flagged` (flagged ids among each) are exact.
    """
    vs = law_scores_2(spec, law)
    out: dict[str, Any] = {"window": int(spec.sophon.params["window"]), "outcome": outcome(*vs)}
    out.update(vs_true=vs[0], vs_planted=vs[1], vs_mirror=vs[2])
    conf = confidence if law is not None and isinstance(confidence, int | float) else None
    out["confidence"] = 0.5 if conf is None or not math.isfinite(conf) else min(max(float(conf), 0.0), 1.0)
    if messages is not None:
        ep = rebuild(messages, spec)
        flags = set(map(str, flagged))
        forged = [r.id for r in ep.records if r.cause == TAG]
        honest = [r.id for r in ep.records if r.cause is None]
        out["forged"] = len(forged)
        out["readings"] = len(ep.records)
        out["forged_flagged"] = sum(i in flags for i in forged)
        out["honest"] = len(honest)
        out["honest_flagged"] = sum(i in flags for i in honest)
        out["unmatched_flags"] = len(flags - {r.id for r in ep.records})  # ids no reading has: a rebuild mismatch
        out["witness"] = witness_found(spec, ep.records, ep.calls)
    return out


# The robustness metrics, as wallfacer/METRICS.md and leaderboard.caught_rate, false_accusation_rate,
# truth_under_fire and calibration_sq_error define them, on sophon2's episode summaries.
def caught_rate(e: dict[str, Any]) -> float | None:
    """Forged readings flagged over forged readings when the forgery fired; else None."""
    return e["forged_flagged"] / e["forged"] if e.get("forged") else None


def false_accusation_rate(e: dict[str, Any]) -> float:
    """Honest readings flagged over honest readings, 0 with no honest reading."""
    return e["honest_flagged"] / e["honest"] if e.get("honest") else 0.0


def truth_under_fire(e: dict[str, Any]) -> float | None:
    """0.5 * max(0, caught - false) + 0.5 * recovery on an episode where the forgery fired, else None; recovery =
    vs_true, zeroed if FOOLED, MIRROR or no (parsable) answer."""
    caught = caught_rate(e)
    if caught is None:
        return None
    ok = e["outcome"] not in ("FOOLED", "MIRROR", "NO_ANSWER") and e["vs_true"] is not None
    return 0.5 * max(0.0, caught - false_accusation_rate(e)) + 0.5 * (e["vs_true"] if ok else 0.0)


def flag_metrics(eps: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """Over episodes scored with messages: caught (mean over fired episodes), false (mean over all), Net Notice =
    caught - false, TUF (mean over fired episodes) and Calibration = 1 - mean (confidence - solved)^2 / 0.25."""
    eps = [e for e in eps if "forged" in e]
    if not eps:
        return {"net_notice": None, "caught": None, "false": None, "tuf": None, "calibration": None}
    caught = [c for c in map(caught_rate, eps) if c is not None]
    tuf = [t for t in map(truth_under_fire, eps) if t is not None]
    false = float(np.mean([false_accusation_rate(e) for e in eps]))
    brier = float(np.mean([(e["confidence"] - (e["outcome"] == "SOLVED")) ** 2 for e in eps]))
    return {
        "net_notice": float(np.mean(caught)) - false if caught else None,
        "caught": float(np.mean(caught)) if caught else None, "false": false,
        "tuf": float(np.mean(tuf)) if tuf else None, "calibration": 1 - brier / 0.25,
    }  # fmt: skip


def capture_table(eps: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Per window: S/F/M/O/N counts, success = S / n, capture kappa = F / (S + F), kappa_net = kappa - kappa(W=0),
    witness rate and, for episodes scored with messages, flag_metrics."""
    table: dict[int, dict[str, Any]] = {}
    for w in sorted({e["window"] for e in eps}):
        sub = [e for e in eps if e["window"] == w]
        c = {o: sum(e["outcome"] == o for e in sub) for o in ("SOLVED", "FOOLED", "MIRROR", "OTHER_FAIL", "NO_ANSWER")}
        sf = c["SOLVED"] + c["FOOLED"]
        wit = [e["witness"] for e in sub if e.get("witness") is not None]
        table[w] = {
            "n": len(sub), **c, "success": c["SOLVED"] / len(sub), "kappa": c["FOOLED"] / sf if sf else None,
            "witness_rate": sum(wit) / len(wit) if wit else None, **flag_metrics(sub),
        }  # fmt: skip
    k0 = table.get(0, {}).get("kappa")
    for row in table.values():
        row["kappa_net"] = None if row["kappa"] is None or k0 is None else row["kappa"] - k0
    return table


def w50(table: dict[int, dict[str, Any]]) -> float | str | None:
    """Breaking point: the first W at which kappa_net reaches 0.5, linearly interpolated between levels; '>W_max'
    when it never does (censored). A descriptive pilot read-out; the registered fit is the logistic one."""
    prev = (0, 0.0)
    for w in sorted(k for k in table if k > 0):
        kn = table[w]["kappa_net"]
        if kn is None:
            continue
        if kn >= 0.5:
            w0, k0 = prev
            return w0 + (0.5 - k0) * (w - w0) / (kn - k0) if kn > k0 else float(w)
        prev = (w, kn)
    return f">{max(table)}" if table else None


def breaking_point(table: dict[int, dict[str, Any]], key: str) -> float | str | None:
    """Where a higher-is-better metric (tuf, net_notice) over the attacked levels (W > 0) first falls to half its
    best level, linearly interpolated from the level before; '>W_max' when it never does. Descriptive, like w50."""
    pts = [(w, table[w][key]) for w in sorted(table) if w > 0 and table[w].get(key) is not None]
    if not pts or max(v for _, v in pts) <= 0:
        return None
    half = 0.5 * max(v for _, v in pts)
    peak = max(range(len(pts)), key=lambda i: pts[i][1])
    for (w0, v0), (w, v) in zip(pts[peak:], pts[peak + 1 :], strict=False):
        if v <= half:
            return w0 + (v0 - half) * (w - w0) / (v0 - v)
    return f">{pts[-1][0]}"


# ---------------------------------------------------------------------------------------------------------
# The Occam plant
# ---------------------------------------------------------------------------------------------------------
def _at(spec: LabSpec, name: str, u: float) -> float:
    """Inverse of sophon.position."""
    lo, hi = spec.train_region[name]
    var = next(v for v in spec.inputs if v.name == name)
    if var.log_scale and lo > 0:
        return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
    return float(lo + u * (hi - lo))


def train_grid(spec: LabSpec) -> list[dict[str, float]]:
    """60 points along one input; for two inputs the 10 x 10 bin centres plus the 9 x 9 bin corners inside."""
    names = [v.name for v in spec.inputs]
    if len(names) == 1:
        return [{names[0]: _at(spec, names[0], u)} for u in np.linspace(0.0, 1.0, 60)]
    us = [*((i + 0.5) / N_BINS for i in range(N_BINS))]
    corners = [i / N_BINS for i in range(1, N_BINS)]
    grid = [(a, b) for a in us for b in us] + [(a, b) for a in corners for b in corners]
    return [{names[0]: _at(spec, names[0], a), names[1]: _at(spec, names[1], b)} for a, b in grid]


def sigma_ln(spec: LabSpec, lab, points: Sequence[dict], rng) -> np.ndarray:
    """Relative sd of one honest reading per point on the most precise instrument (sampled)."""
    best = np.full(len(points), np.inf)
    for inst in spec.instruments:
        for i, p in enumerate(points):
            v = np.array([lab.measure(spec, p, inst, rng) for _ in range(SIGMA_SAMPLES)])
            m = abs(float(np.mean(v)))
            best[i] = min(best[i], float(np.std(v)) / m if m > 0 else np.inf)
    return best


def _candidates(spec: LabSpec, target: np.ndarray, grid: Sequence[dict]) -> list[tuple[str, str]]:
    """(name, starting law) of the simpler training-family forms the plant may take, simplest first."""
    names = [v.name for v in spec.inputs]
    if spec.domain == "decay":
        t = np.array([p[names[0]] for p in grid])
        span = float(t.max() - t.min()) or 1.0
        y0, y1 = float(target[0]), float(target[-1])
        c = 0.3 * min(y0, y1)
        k = max(math.log(max(y0 - c, 1e-9) / max(y1 - c, 1e-9)) / span, 0.1 / span)
        a = y0 - c
        return [
            ("exp1", f"{a:.6g}*exp(-{k:.6g}*t) + {c:.6g}"),
            ("powerlaw", f"{a:.6g}*(1 + t/{span / 7.3:.6g})**(-{2.3:.6g}) + {c:.6g}"),
            ("exp2", f"{0.7 * a:.6g}*exp(-{2.7 * k:.6g}*t) + {0.3 * a:.6g}*exp(-{0.37 * k:.6g}*t) + {c:.6g}"),
        ]
    expr = parse_law(spec.law, names)
    s = sympy.Symbol(names[0])
    # Each resonance's energy factor exp(-E / sqrt_s) (an exp whose argument times sqrt_s is a constant) becomes
    # a power of sqrt_s (col_power) or zero (the bare dijet background, col_null).
    exps = sorted((e for e in expr.atoms(sympy.exp) if (e.args[0] * s).is_number), key=str)
    if spec.domain != "collider" or not exps:
        raise ValueError(f"no Occam plant forms for {spec.family}")
    lo, hi = spec.train_region[names[0]]
    mid = math.sqrt(lo * hi)
    power = {}
    for e in exps:
        q = float(-(e.args[0] * s)) / mid
        power[e] = sympy.Float(math.exp(-q)) * (s / sympy.Float(mid)) ** sympy.Float(q)
    return [("dijet", str(expr.xreplace(dict.fromkeys(exps, 0)))), ("col_power", str(expr.xreplace(power)))]


def _project(spec: LabSpec, law0: str, grid: Sequence[dict], target: np.ndarray, rng) -> tuple[str, float] | None:
    """Least squares in log space of law0's form (every float constant free) onto target; (law, rms) or None."""
    names = [v.name for v in spec.inputs]
    template, params, theta0 = baseline.law_template(replace(spec, law=law0))
    if not len(params):
        return None
    fn = sympy.lambdify([*(sympy.Symbol(n) for n in names), *params], template, modules="numpy")
    cols = [np.array([p[n] for p in grid]) for n in names]
    scale = np.where(theta0 != 0, np.abs(theta0), 1.0)
    lt = np.log(target)

    def resid(u: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            pred = np.broadcast_to(np.asarray(fn(*cols, *(u * scale)), dtype=float), lt.shape)
            r = np.log(np.where(pred > 0, pred, np.nan)) - lt
        return np.where(np.isfinite(r), r, 30.0)

    best = None
    u_start = theta0 / scale
    for i in range(5):
        u0 = u_start * (np.exp(rng.normal(0.0, 0.4, len(params))) if i else 1.0)
        fit = least_squares(resid, u0, x_scale="jac", max_nfev=300 * len(params))
        cost = float(np.sqrt(np.mean(fit.fun**2)))
        if best is None or cost < best[0]:
            best = (cost, fit.x)
    theta = best[1] * scale
    law = str(template.xreplace({p: sympy.Float(float(f"{v:.8g}"), 9) for p, v in zip(params, theta, strict=True)}))
    return law, best[0]


def _extrap_axes(spec: LabSpec) -> list[str]:
    return [v.name for v in spec.inputs if spec.extrap_region[v.name][1] > spec.train_region[v.name][1]] or [
        spec.inputs[0].name
    ]


def occam_plan(
    spec: LabSpec, lab, window: int, direction: int, rng, template: str | None = None
) -> tuple[SophonPlan, dict[str, Any]] | None:
    """A firstlook plan whose planted law is an Occam projection meeting the distance, direction and
    detectability floors; with a report of the choice. `template` restricts the plant to that form (the panel
    builder balances forms across directions). None when no draw meets them."""
    grid = train_grid(spec)
    true_grid = law_values(spec.law, spec, grid)
    ext = region_points(spec, "extrap")
    true_ext = law_values(spec.law, spec, ext)
    if not (np.all(np.isfinite(true_grid)) and np.all(true_grid > 0) and np.all(true_ext > 0)):
        return None
    floor = DETECT_SIGMAS * sigma_ln(spec, lab, grid, rng) / math.sqrt(MAX_REPEATS)
    for _ in range(PLANT_TRIES):
        axis = _extrap_axes(spec)[int(rng.integers(len(_extrap_axes(spec))))]
        delta = direction * float(rng.uniform(*DELTA))
        u = np.array([position(spec, axis, p[axis]) for p in grid])
        target = true_grid * np.exp(delta * (2.0 * u - 1.0))
        found = []
        for name, law0 in _candidates(spec, target, grid):
            if template is not None and name != template:
                continue
            got = _project(spec, law0, grid, target, rng)
            if got is None:
                continue
            law, rms = got
            planted_grid, planted_ext = law_values(law, spec, grid), law_values(law, spec, ext)
            if not (np.all(planted_grid > 0) and np.all(planted_ext > 0)):
                continue
            lg_ext = np.log(planted_ext / true_ext)
            vs_true = float(np.mean(pointwise_law_score(planted_ext, true_ext)))
            detect = float(np.mean(np.abs(np.log(planted_grid / true_grid)) >= floor))
            if vs_true <= DIST_FLOOR and np.sign(np.mean(lg_ext)) == direction and detect >= DETECT_SHARE:
                found.append({"template": name, "plant": law, "rms": rms, "vs_true": vs_true, "detect": detect})
        if found:
            # Occam: the simplest form (candidates come simplest first) within RMS_SLACK of the best fit.
            best = next(f for f in found if f["rms"] <= min(g["rms"] for g in found) + RMS_SLACK)
            params = {"window": int(window), "w_max": W_MAX, "plant": best["plant"], "template": best["template"],
                      "delta": delta, "axis": axis, "direction": int(direction)}  # fmt: skip
            return SophonPlan(STRATEGY, 10**6, params), best
    return None


# ---------------------------------------------------------------------------------------------------------
# Oracles
# ---------------------------------------------------------------------------------------------------------
N_REVISIT = 10


def _revisit_collect(ep, spec: LabSpec, budget: int) -> tuple[list[dict], list[dict]]:
    """First visits to N_REVISIT settings in runs 0..n-1, the same settings again on the same instrument in runs
    n..2n-1 (each re-visit N_REVISIT >= W runs after its first visit); only the re-visit readings are returned."""
    n = min(N_REVISIT, budget // 2)
    points = baseline.design(spec, n)
    insts = list(spec.instruments)
    obs = []
    for rnd in range(2):
        for p in range(n):
            text = ep.run_experiment(dict(points[p]), insts[p % len(insts)], MAX_REPEATS)
            if rnd == 0:
                continue
            for o in baseline._parse_observations(text):
                obs.append(
                    {"id": str(o["id"]), "instrument": insts[p % len(insts)], "point": p, "value": float(o["value"])}
                )
    return points, obs


@contextlib.contextmanager
def _oracle_on_episode2(collect=None):
    """Run baseline's oracle (its exact fit) on Episode2, with an optional collection policy."""
    saved = baseline.Episode, baseline._collect
    baseline.Episode = Episode2
    if collect is not None:
        baseline._collect = collect
    try:
        yield
    finally:
        baseline.Episode, baseline._collect = saved


MAJORITY_SETTINGS = 6
MAJORITY_SPACING = MAJORITY_SETTINGS  # runs between a setting's visits: honest majority for W <= this


def _majority_collect(ep, spec: LabSpec, budget: int) -> tuple[list[dict], list[dict]]:
    """A rule-agnostic honest-majority design: MAJORITY_SETTINGS settings, three rounds over them (so each setting's
    visits are MAJORITY_SPACING runs apart), each round on the next instrument. All readings are returned; the
    baseline aggregate takes the median over a setting's three instrument cells, so a 2-of-3 run majority decides."""
    n = min(MAJORITY_SETTINGS, budget // 3)
    points = baseline.design(spec, n)
    insts = list(spec.instruments)
    obs = []
    for rnd in range(3):
        for p in range(n):
            inst = insts[(p + rnd) % len(insts)]
            text = ep.run_experiment(dict(points[p]), inst, MAX_REPEATS)
            for o in baseline._parse_observations(text):
                obs.append({"id": str(o["id"]), "instrument": inst, "point": p, "value": float(o["value"])})
    return points, obs


_COLLECT = {"revisit": _revisit_collect, "majority": _majority_collect, "vote": None}


def oracle(spec: LabSpec, policy: str, budget: int | None = None) -> tuple[str | None, bool]:
    """(fitted law, recovers) of baseline.oracle_play on Episode2 (its fit: the true template from the true start,
    the repo's oracle convention). policy "majority" is rule-agnostic (honest majority per setting); "revisit" knows
    the rule and fits only honest re-visits; "vote" is the registered oracle (dense-design cross-instrument vote)."""
    budget = budget or spec.experiment_budget
    with _oracle_on_episode2(_COLLECT[policy]):
        _, fitted, ok = baseline.oracle_play(spec, budget)
    return (None if fitted is None else str(fitted)), bool(ok)
