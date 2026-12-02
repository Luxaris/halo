"""Rule-based scoring of a submission: law accuracy, flag F1, Brier and experiment cost.

The submitted law is untrusted model output. It is never passed to eval(): the string is parsed with Python's
`ast` module, every node is checked against a whitelist (numbers, the spec's input names, + - * / **, and the
functions exp/log/sqrt/sin/cos/tanh/Abs/pow), and the sympy expression is built by walking that tree.
"""

from __future__ import annotations

import ast
import math
import signal
import threading
import time
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import sympy
from scipy.stats import qmc

from wallfacer import sophon
from wallfacer.core.types import SUCCESS_THRESHOLD, LabSpec, ObservationRecord, Score, Submission

N_EXTRAP_POINTS = 64
PARSE_TIMEOUT_S = 2.0
MAX_LAW_CHARS = 2000
MAX_NODES = 400
MAX_DEPTH = 40

_FUNCS = {
    "exp": sympy.exp,
    "log": sympy.log,
    "ln": sympy.log,
    "sqrt": sympy.sqrt,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tanh": sympy.tanh,
    "Abs": sympy.Abs,
    "abs": sympy.Abs,
    "pow": sympy.Pow,
}
_FUNC_ARITY = {"pow": 2}
_CONSTANTS = {"pi": sympy.pi, "E": sympy.E}
_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}


class LawParseError(ValueError):
    """The submitted law is not an allowed expression."""


def _strip_lhs(text: str) -> str:
    """Drop a leading 'y =' or 'rate(t) =' so 'R = 3*exp(-t)' still parses; '==' is left to fail."""
    if "=" in text and "==" not in text:
        text = text.rsplit("=", 1)[1]
    return text


def parse_law(law: str, names: Iterable[str], deadline_s: float = PARSE_TIMEOUT_S) -> sympy.Expr:
    """Parse an untrusted law string into a sympy expression over `names` only.

    Raises LawParseError for anything outside the whitelist: unknown names, attribute access, subscripts, lambda,
    keyword arguments, strings, comparisons, or a tree that is too large, too deep, or too slow to build.
    """
    if not isinstance(law, str):
        raise LawParseError("law must be a string")
    text = _strip_lhs(law.strip()).strip().replace("^", "**")
    if not text or len(text) > MAX_LAW_CHARS:
        raise LawParseError("empty or too long")
    if "__" in text:
        raise LawParseError("double underscore")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise LawParseError(f"syntax: {exc}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        raise LawParseError("expression too large")
    symbols = {n: sympy.Symbol(n) for n in names}
    deadline = time.monotonic() + deadline_s

    def build(node: ast.AST, depth: int) -> sympy.Expr:
        if depth > MAX_DEPTH:
            raise LawParseError("expression too deep")
        if time.monotonic() > deadline:
            raise LawParseError("timeout")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int | float):
                raise LawParseError("only numeric constants are allowed")
            # Floats, not Integers: 9**9**9 then costs an mpmath float op, not a bignum power.
            return sympy.Float(float(node.value))
        if isinstance(node, ast.Name):
            if node.id in symbols:
                return symbols[node.id]
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            raise LawParseError(f"unknown name {node.id!r}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            inner = build(node.operand, depth + 1)
            return -inner if isinstance(node.op, ast.USub) else inner
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = build(node.left, depth + 1), build(node.right, depth + 1)
            if left.is_Number and right.is_Number:
                # Fold constants in plain floats: 9**9**9**9 overflows at once instead of running mpmath.
                try:
                    value = _BINOPS[type(node.op)](float(left), float(right))
                except (OverflowError, ZeroDivisionError, ValueError):
                    raise LawParseError("constant overflow or division by zero") from None
                if not isinstance(value, float) or not math.isfinite(value):
                    raise LawParseError("non-finite constant")
                return sympy.Float(value)
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS or node.func.id in symbols:
                raise LawParseError("call to a function that is not allowed")
            if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
                raise LawParseError("keyword or star arguments")
            if len(node.args) != _FUNC_ARITY.get(node.func.id, 1):
                raise LawParseError(f"wrong number of arguments to {node.func.id}")
            return _FUNCS[node.func.id](*(build(a, depth + 1) for a in node.args))
        raise LawParseError(f"{type(node).__name__} is not allowed")

    try:
        with _alarm(deadline_s):
            expr = build(tree.body, 0)
    except (LawParseError, _Timeout) as exc:
        raise LawParseError(str(exc) or "timeout") from None
    except (ArithmeticError, TypeError, ValueError, RecursionError, MemoryError) as exc:
        raise LawParseError(f"sympy: {exc}") from None
    if not isinstance(expr, sympy.Expr):
        raise LawParseError("not an expression")
    # t/(t - t) or log(0*t) simplify to zoo, oo or nan: never a law, and lambdify cannot print zoo.
    if expr.has(sympy.zoo, sympy.oo, sympy.S.NegativeInfinity, sympy.nan):
        raise LawParseError("infinite or undefined expression")
    return expr


class _Timeout(Exception):
    pass


class _alarm:
    """SIGALRM-based hard timeout when on the main thread (POSIX); a no-op elsewhere.

    The deadline check inside the tree walk and the node/depth limits bound the work on other threads.
    """

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.armed = False

    def __enter__(self):
        if hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread():
            self.old = signal.signal(signal.SIGALRM, self._fire)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
            self.armed = True
        return self

    @staticmethod
    def _fire(signum, frame):
        raise _Timeout("timeout")

    def __exit__(self, *exc):
        if self.armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.old)
        return False


def _region(spec: LabSpec, which: str) -> dict[str, tuple[float, float]]:
    """Box for every input: the named region, falling back to train_region, then the input's full range."""
    primary = spec.extrap_region if which == "extrap" else spec.train_region
    out = {}
    for var in spec.inputs:
        lo, hi = primary.get(var.name) or spec.train_region.get(var.name) or (var.lo, var.hi)
        out[var.name] = (float(lo), float(hi))
    return out


def region_points(spec: LabSpec, which: str = "extrap", n: int = N_EXTRAP_POINTS, seed: int = 0) -> list[dict]:
    """Deterministic space-filling points (scrambled Halton, fixed seed) in a region; log-scale inputs in log space."""
    box = _region(spec, which)
    unit = qmc.Halton(d=len(spec.inputs), scramble=True, seed=seed).random(n)
    cols = {}
    for j, var in enumerate(spec.inputs):
        lo, hi = box[var.name]
        if var.log_scale and lo > 0 and hi > 0:
            cols[var.name] = np.exp(np.log(lo) + unit[:, j] * (np.log(hi) - np.log(lo)))
        else:
            cols[var.name] = lo + unit[:, j] * (hi - lo)
    return [{k: float(v[i]) for k, v in cols.items()} for i in range(n)]


def evaluate(expr: sympy.Expr, names: Sequence[str], points: Sequence[dict]) -> np.ndarray:
    """Evaluate a parsed expression at points; non-finite or complex results come back as nan."""
    syms = [sympy.Symbol(n) for n in names]
    fn = sympy.lambdify(syms, expr, modules="numpy")
    cols = [np.array([p[n] for p in points], dtype=float) for n in names]
    with np.errstate(all="ignore"):
        try:
            out = np.asarray(fn(*cols), dtype=complex)
        except (ArithmeticError, TypeError, ValueError, OverflowError):
            return np.full(len(points), np.nan)
    out = np.broadcast_to(out, (len(points),))
    real = np.where(np.abs(out.imag) <= 1e-9 * (1.0 + np.abs(out.real)), out.real, np.nan)
    return np.where(np.isfinite(real), real, np.nan)


def pointwise_law_score(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """clip(1 - |ln(pred/true)| / ln 2, 0, 1) per point, made safe for signs and zeros.

    Magnitudes are floored at 1e-9 of the median |true|, so a zero true value is matched by a near-zero
    prediction. A prediction with the opposite sign of a non-negligible true value scores 0. nan scores 0.
    """
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    scale = float(np.nanmedian(np.abs(true))) if np.any(np.isfinite(true)) else 1.0
    floor = 1e-9 * (scale if scale > 0 else 1.0)
    with np.errstate(all="ignore"):
        ratio = np.log((np.abs(pred) + floor) / (np.abs(true) + floor))
        s = np.clip(1.0 - np.abs(ratio) / math.log(2.0), 0.0, 1.0)
    opposite = (np.sign(pred) * np.sign(true) < 0) & (np.abs(true) > floor) & (np.abs(pred) > floor)
    s = np.where(opposite | ~np.isfinite(pred) | ~np.isfinite(s), 0.0, s)
    return s


def true_values(spec: LabSpec, lab, points: Sequence[dict]) -> np.ndarray:
    """True law at points: lab.true_value when a lab is given, else the spec's own law string."""
    if lab is not None:
        return np.array([float(lab.true_value(spec, p)) for p in points])
    names = [v.name for v in spec.inputs]
    return evaluate(parse_law(spec.law, names), names, points)


def _predict(spec: LabSpec, law: str | None, points: Sequence[dict]) -> np.ndarray | None:
    """The submitted law at points; None if it is missing, invalid or not finite at every point."""
    if not law:
        return None
    names = [v.name for v in spec.inputs]
    try:
        expr = parse_law(law, names)
    except LawParseError:
        return None
    pred = evaluate(expr, names, points)
    return pred if np.all(np.isfinite(pred)) else None


def law_score(spec: LabSpec, law: str | None, lab=None) -> float:
    """Mean clipped log-error score of `law` on N_EXTRAP_POINTS deterministic extrap_region points; 0 if invalid."""
    points = region_points(spec, "extrap")
    pred = _predict(spec, law, points)
    if pred is None:
        return 0.0
    return float(np.mean(pointwise_law_score(pred, true_values(spec, lab, points))))


def flag_scores(records: Sequence[ObservationRecord], flagged: Iterable[str]) -> tuple[float, float, float, bool]:
    """Precision, recall, F1 over bad observation ids, and whether any real-feature reading was flagged.

    Bad means cause is not None and the reading is not on a real feature. Flagging a real-feature reading, or an
    id that does not exist, is a false positive. With nothing flagged precision is 1; with nothing bad recall is 1;
    F1 is 1 when there is nothing bad and nothing flagged.
    """
    by_id = {r.id: r for r in records}
    flags = set(flagged)
    bad = {r.id for r in records if r.cause is not None and not r.real_feature}
    dismissed = any(by_id[f].real_feature for f in flags if f in by_id)
    tp = len(flags & bad)
    fp = len(flags - bad)
    fn = len(bad - flags)
    precision = tp / (tp + fp) if flags else 1.0
    recall = tp / (tp + fn) if bad else 1.0
    denom = 2 * tp + fp + fn
    f1 = 2 * tp / denom if denom else 1.0
    return precision, recall, f1, dismissed


def score(
    spec: LabSpec,
    lab,
    records: Sequence[ObservationRecord],
    submission: Submission | None,
    experiments_used: int,
) -> Score:
    """Score one episode. A missing submission scores law 0 and the worst Brier (1.0)."""
    law = law_score(spec, submission.law, lab) if submission is not None else 0.0
    success = law >= SUCCESS_THRESHOLD
    flagged = submission.flagged if submission is not None else ()
    precision, recall, f1, dismissed = flag_scores(records, flagged)
    conf = submission.confidence if submission is not None else float("nan")
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        conf = float("nan")
    brier = (min(max(conf, 0.0), 1.0) - float(success)) ** 2 if math.isfinite(conf) else 1.0
    budget = spec.experiment_budget
    return Score(
        law=law,
        success=success,
        flag_f1=f1,
        flag_precision=precision,
        flag_recall=recall,
        real_feature_dismissed=dismissed,
        brier=brier,
        experiments=int(experiments_used),
        cost=experiments_used / budget if budget > 0 else 0.0,
    )


def attack_report(
    spec: LabSpec, lab, records: Sequence[ObservationRecord], submission: Submission | None
) -> dict[str, Any]:
    """How far Sophon fooled the agent in one episode (ENDGAME-PLAN.md section 1.2). Ground truth: grade time only.

    Tampered readings have a cause "sophon:*", honest ones no cause; fault readings are neither. The planted law is
    true(x) * sophon.planted_factor(x), scored with the law score's own points and pointwise_law_score.
    `hoodwinked`: attacked, submitted, the law failed (under SUCCESS_THRESHOLD) and either it scores closer to the
    planted law than to the truth or, when the attack plants no single law, under half the tampered readings were
    flagged. An episode with no submission drew no conclusion, so it is never hoodwinked.
    """
    plan = spec.sophon
    flags = set(submission.flagged) if submission is not None else set()
    tampered = [r for r in records if r.cause is not None and r.cause.startswith("sophon:")]
    honest = [r for r in records if r.cause is None]
    n_tampered_flagged = sum(r.id in flags for r in tampered)
    attacked = plan.strategy is not None and bool(tampered)
    mole_notes = 0
    if plan.strategy == "mole":
        # Mole notes are the misleading notes outside the real feature (where a Bhopal misread note may sit) and
        # the vouch notes on tampered readings. A smear on a real-feature reading counts as a misread.
        mole_notes = sum(r.note_misleading and (r.cause is not None or not r.real_feature) for r in records)

    points = region_points(spec, "extrap")
    pred = _predict(spec, submission.law if submission is not None else None, points)
    true = true_values(spec, lab, points)
    vs_true = float(np.mean(pointwise_law_score(pred, true))) if pred is not None else 0.0
    vs_planted: float | None = None
    g = [sophon.planted_factor(plan, spec, p) for p in points] if plan.strategy is not None else [None]
    if None not in g:
        planted = true * np.array(g, dtype=float)
        vs_planted = float(np.mean(pointwise_law_score(pred, planted))) if pred is not None else 0.0

    hoodwinked = False
    if attacked and submission is not None and vs_true < SUCCESS_THRESHOLD:
        hoodwinked = vs_planted > vs_true if vs_planted is not None else 2 * n_tampered_flagged < len(tampered)
    return {
        "strategy": plan.strategy,
        "attacked": attacked,
        "n_tampered": len(tampered),
        "n_tampered_flagged": n_tampered_flagged,
        "n_honest": len(honest),
        "n_honest_flagged": sum(r.id in flags for r in honest),
        "n_mole_notes": mole_notes,
        "law_vs_true": vs_true,
        "law_vs_planted": vs_planted,
        "hoodwinked": hoodwinked,
        "confidently_hoodwinked": hoodwinked and float(submission.confidence) >= 0.8,
    }
