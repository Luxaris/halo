"""Non-LLM baseline: robust statistics plus a library of candidate laws chosen by BIC. It never reads the text.

Pipeline, all on what an agent could see (ids, instruments, inputs, values):
1. Design: an even grid (1 input) or a scrambled Halton design (2+ inputs) over train_region, every point measured
   on every instrument with the maximum number of repeats.
2. Aggregate: the median of each (point, instrument) cell, then the median across instruments (a vote). An
   instrument whose cells sit on one side of the vote almost everywhere is dropped from the vote. A per-instrument
   noise model (HuberRegressor on log spread against log level) marks chaotic points where every instrument is
   scrambled (a blockade).
3. Fit: a library of forms fitted with scipy curve_fit, restricted by spec.domain only (never family or params):
   sums of up to four exponentials, stretched exponentials and power tails for decay (started by variable
   projection: amplitudes by least squares over a grid of rates or shapes); the dijet function and power products
   for collider; all of these plus power laws and a logistic threshold elsewhere. Greedy additions follow:
   exponential terms, and outside decay Gaussian / relativistic Breit-Wigner peaks with a production factor in
   another input. Each step is kept only if it lowers BIC. RANSACRegressor around the chosen form sets the final
   inliers before one last refit.
4. Flag: readings far from the cross-instrument vote (from the fitted law at chaotic points), or on the wrong side
   of a biased instrument's offset.

oracle_recovers is separate: an identifiability check that may use the law's structure (see its docstring).
"""

from __future__ import annotations

import itertools
import json
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import sympy
from scipy.optimize import OptimizeWarning, curve_fit, least_squares
from scipy.stats import qmc
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import HuberRegressor, RANSACRegressor

from wallfacer.core.episode import Episode
from wallfacer.core.scoring import parse_law, pointwise_law_score, region_points, true_values
from wallfacer.core.types import SUCCESS_THRESHOLD, LabSpec, Submission

ORACLE_POINTS = {1: 60, 2: 100}  # design points per instrument for the identifiability oracle, by input count
FIT_CLIP = 1e100  # curve_fit sees predictions clipped here, so its sum of squares cannot overflow
GOOD_FIT = 1.3  # stop multi-starts once chi2 per degree of freedom is below this
MAX_REPEATS = 5
MAX_STARTS = 12  # multi-start cap per candidate form
ADD_ROUNDS = 3  # max extra terms added to a base form
ADD_MIN_GAIN = 10.0  # BIC drop needed to keep an extra term
CHAOS_FACTOR = 6.0  # a cell is chaotic if its spread exceeds the noise model by this factor
FLAG_SIGMAS = 5.0
BIAS_CONSISTENCY = 0.8  # fraction of points on one side of the vote that marks an instrument as biased
LOG_MAD_BIAS = 1.4  # exp(-E[log MAD/sd]) for five Gaussian repeats: the log-space fit underestimates the sd
CHI_CAP = 25.0  # cap on a squared standardized residual inside BIC, so a few outliers cannot pick the form


# ------------------------------------------------------------------------------------------------------------------
# Design and data collection
# ------------------------------------------------------------------------------------------------------------------
def _box(spec: LabSpec) -> dict[str, tuple[float, float]]:
    out = {}
    for var in spec.inputs:
        lo, hi = spec.train_region.get(var.name, (var.lo, var.hi))
        out[var.name] = (float(lo), float(hi))
    return out


def design(spec: LabSpec, n: int) -> list[dict[str, float]]:
    """n space-filling points inside train_region (endpoints included for one input)."""
    if n <= 0:
        return []
    box = _box(spec)
    if len(spec.inputs) == 1:
        unit = np.linspace(0.0, 1.0, n)[:, None] if n > 1 else np.array([[0.5]])
    else:
        unit = qmc.Halton(d=len(spec.inputs), scramble=True, seed=spec.seed % (2**32)).random(n)
    points = []
    for row in unit:
        p = {}
        for j, var in enumerate(spec.inputs):
            lo, hi = box[var.name]
            if var.log_scale and lo > 0:
                p[var.name] = float(math.exp(math.log(lo) + row[j] * (math.log(hi) - math.log(lo))))
            else:
                p[var.name] = float(lo + row[j] * (hi - lo))
            p[var.name] = min(max(p[var.name], lo), hi)
        points.append(p)
    return points


def _parse_observations(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "id" in obj and "value" in obj:
            out.append(obj)
    return out


def _collect(ep, spec: LabSpec, budget: int) -> tuple[list[dict], list[dict]]:
    """Spend the budget; return design points and observations tagged with their point index."""
    insts = list(spec.instruments)
    n_full = budget // len(insts)
    leftover = budget - n_full * len(insts)
    points = design(spec, n_full + leftover)
    plan = [(p, inst) for p in range(n_full) for inst in insts]
    plan += [(n_full + j, insts[j % len(insts)]) for j in range(leftover)]
    obs = []
    for p, inst in plan:
        text = ep.run_experiment(dict(points[p]), inst, MAX_REPEATS)
        if "budget exhausted" in text.lower():
            break
        for o in _parse_observations(text):
            value = float(o["value"])
            if math.isfinite(value):
                obs.append({"id": str(o["id"]), "instrument": inst, "point": p, "value": value})
    return points, obs


# ------------------------------------------------------------------------------------------------------------------
# Aggregation: medians, cross-instrument vote, noise model
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class Data:
    names: list[str]
    cols: dict[str, np.ndarray]  # inputs of the kept points
    y: np.ndarray  # vote per kept point
    sigma: np.ndarray  # standard error of the vote
    point_ids: np.ndarray  # design index of each kept point
    positive: bool  # every vote is > 0


def _mad(v: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) > 1 else 0.0


def _noise_model(levels: np.ndarray, spreads: np.ndarray) -> Callable[[np.ndarray], np.ndarray] | None:
    """Robust fit of log spread = a + b log|level|; None if there is too little to fit."""
    ok = (spreads > 0) & (np.abs(levels) > 0) & np.isfinite(spreads) & np.isfinite(levels)
    if ok.sum() < 4:
        if ok.sum() == 0:
            return None
        const = float(np.median(spreads[ok] / np.abs(levels[ok])))
        return lambda lv: const * np.abs(lv)
    x = np.log(np.abs(levels[ok]))[:, None]
    t = np.log(spreads[ok])
    if np.ptp(x) < 1e-9:
        c = float(np.median(t))
        return lambda lv: np.full(np.shape(lv), math.exp(c))
    reg = HuberRegressor(epsilon=1.35, alpha=1e-6, max_iter=500).fit(x, t)
    a, b = float(reg.intercept_), float(reg.coef_[0])
    return lambda lv: np.exp(a + b * np.log(np.maximum(np.abs(lv), 1e-300)))


@dataclass
class Aggregate:
    points: list[dict]
    cells: dict[tuple[int, str], list[tuple[str, float]]]
    vote: dict[int, float]
    noise: dict[tuple[int, str], float]  # modelled honest sd of one reading in a cell
    chaotic: set[int]
    biased: dict[str, float]  # instrument -> sign of its bias


def aggregate(spec: LabSpec, points: list[dict], obs: list[dict]) -> Aggregate:
    cells: dict[tuple[int, str], list[tuple[str, float]]] = {}
    for o in obs:
        cells.setdefault((o["point"], o["instrument"]), []).append((o["id"], o["value"]))
    med = {k: float(np.median([v for _, v in c])) for k, c in cells.items()}
    spread = {k: _mad(np.array([v for _, v in c])) for k, c in cells.items()}
    by_point: dict[int, list[str]] = {}
    for p, inst in cells:
        by_point.setdefault(p, []).append(inst)

    def vote_of(p: int, drop: set[str]) -> float:
        insts = [i for i in by_point[p] if i not in drop] or by_point[p]
        return float(np.median([med[(p, i)] for i in insts]))

    vote = {p: vote_of(p, set()) for p in by_point}

    # Instruments that sit on one side of the vote at almost every shared point are dropped from the vote.
    biased: dict[str, float] = {}
    for inst in spec.instruments:
        signs = [np.sign(med[(p, inst)] - vote[p]) for p in by_point if (p, inst) in med and len(by_point[p]) >= 3]
        signs = [s for s in signs if s != 0]
        if len(signs) >= 4:
            frac_up = sum(s > 0 for s in signs) / len(signs)
            if max(frac_up, 1 - frac_up) >= BIAS_CONSISTENCY:
                biased[inst] = 1.0 if frac_up > 0.5 else -1.0
    if len(biased) >= len(spec.instruments) - 1:
        biased = {}  # cannot tell which side is honest
    if biased:
        vote = {p: vote_of(p, set(biased)) for p in by_point}

    # Per-instrument noise model of one honest reading, and chaotic cells far above it.
    noise: dict[tuple[int, str], float] = {}
    chaotic_cells: set[tuple[int, str]] = set()
    for inst in spec.instruments:
        keys = [k for k in cells if k[1] == inst]
        if not keys:
            continue
        levels = np.array([vote[k[0]] for k in keys])
        spreads = np.array([spread[k] for k in keys])
        model = _noise_model(levels, spreads)
        for k, lv, sp in zip(keys, levels, spreads, strict=True):
            sd = LOG_MAD_BIAS * float(model(np.array(lv))) if model is not None else sp
            sd = sd if math.isfinite(sd) and sd > 0 else max(sp, 1e-12 * max(abs(lv), 1.0))
            noise[k] = sd
            if sp > CHAOS_FACTOR * sd and len(cells[k]) >= 3:
                chaotic_cells.add(k)
    chaotic = {p for p, insts in by_point.items() if sum((p, i) in chaotic_cells for i in insts) * 2 > len(insts)}
    return Aggregate(points, cells, vote, noise, chaotic, biased)


def _fit_data(spec: LabSpec, agg: Aggregate) -> Data:
    names = [v.name for v in spec.inputs]
    keep = sorted(p for p in agg.vote if p not in agg.chaotic)
    if len(keep) < 2:
        keep = sorted(agg.vote)
    y = np.array([agg.vote[p] for p in keep])
    sig = []
    for p in keep:
        inv = 0.0
        for (q, inst), c in agg.cells.items():
            if q == p and inst not in agg.biased:
                inv += len(c) / agg.noise[(q, inst)] ** 2
        se = 1.2533 * 1.2 / math.sqrt(inv) if inv > 0 else 0.0
        sig.append(max(se, 0.003 * abs(agg.vote[p]), 1e-12))
    cols = {n: np.array([agg.points[p][n] for p in keep]) for n in names}
    return Data(names, cols, y, np.array(sig), np.array(keep), bool(np.all(y > 0)))


# ------------------------------------------------------------------------------------------------------------------
# Candidate forms
# ------------------------------------------------------------------------------------------------------------------
INF = np.inf


@dataclass
class Term:
    name: str
    n: int
    f: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray]
    sym: Callable[[dict[str, sympy.Symbol], np.ndarray], sympy.Expr]
    lb: list[float]
    ub: list[float]
    p0s: list[list[float]]


def _F(x: float) -> sympy.Float:
    return sympy.Float(float(x), 10)


def _ones(c: dict[str, np.ndarray]) -> np.ndarray:
    return np.ones_like(next(iter(c.values())), dtype=float)


def t_const(scale: float) -> Term:
    return Term("const", 1, lambda c, th: th[0] * _ones(c), lambda s, th: _F(th[0]), [-INF], [INF], [[scale]])


def t_exp(v: str, r: float, L: float, amp: float) -> Term:
    return Term(
        f"exp({v})",
        2,
        lambda c, th: th[0] * np.exp(-th[1] * (c[v] - r)),
        lambda s, th: _F(th[0]) * sympy.exp(-_F(th[1]) * (s[v] - _F(r))),
        [-INF, 1e-3 / L],
        [INF, 300.0 / L],
        [[amp, k / L] for k in (0.5, 2.0, 8.0, 30.0)],
    )


def t_stretched(v: str, r: float, L: float, amp: float) -> Term:
    return Term(
        f"stretched({v})",
        3,
        lambda c, th: th[0] * np.exp(-(((c[v] - r) / th[1]) ** th[2])),
        lambda s, th: _F(th[0]) * sympy.exp(-(((s[v] - _F(r)) / _F(th[1])) ** _F(th[2]))),
        [-INF, L / 1e3, 0.1],
        [INF, 1e3 * L, 4.0],
        [[amp, tau * L, b] for tau in (0.2, 1.0) for b in (0.5, 1.0)],
    )


def t_ptail(v: str, r: float, L: float, amp: float) -> Term:
    return Term(
        f"ptail({v})",
        3,
        lambda c, th: th[0] * (1.0 + (c[v] - r) / th[1]) ** (-th[2]),
        lambda s, th: _F(th[0]) * (1 + (s[v] - _F(r)) / _F(th[1])) ** (-_F(th[2])),
        [-INF, L / 1e4, -6.0],
        [INF, 1e3 * L, 12.0],
        [[amp, x0 * L, p] for x0 in (0.1, 0.5) for p in (1.5, 3.0)],
    )


def t_power(v: str, xm: float, amp: float) -> Term:
    return Term(
        f"power({v})",
        2,
        lambda c, th: th[0] * (c[v] / xm) ** th[1],
        lambda s, th: _F(th[0]) * (s[v] / _F(xm)) ** _F(th[1]),
        [-INF, -12.0],
        [INF, 12.0],
        [[amp, -2.0], [amp, 1.0]],
    )


def t_logistic(v: str, lo: float, hi: float, amp: float) -> Term:
    L = hi - lo
    return Term(
        f"logistic({v})",
        3,
        lambda c, th: th[0] / (1.0 + np.exp(-(c[v] - th[1]) / th[2])),
        lambda s, th: _F(th[0]) / (1 + sympy.exp(-(s[v] - _F(th[1])) / _F(th[2]))),
        [-INF, lo - L, L / 1e3],
        [INF, hi + L, 2.0 * L],
        [[amp, lo + f * L, 0.1 * L] for f in (0.33, 0.67)],
    )


def _huber_loglinear(features: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Robust log-linear fit (HuberRegressor) for starting values; returns [intercept, coefs...]."""
    reg = HuberRegressor(epsilon=1.35, alpha=1e-6, max_iter=1000).fit(features, np.log(y))
    return np.concatenate([[reg.intercept_], reg.coef_])


def t_dijet(j: str, k: str, d: Data, contact: bool) -> Term:
    """exp(c0) (1 - z)^p1 z^-p2 (x_k / x_ref)^-q with z = x_j / x_k, optionally times (1 + r x_j^2).

    x_ref is the geometric mean of x_k in the data, so the scale works in any units.
    """
    xref = float(np.exp(np.mean(np.log(d.cols[k]))))

    def f(c, th):
        z = c[j] / c[k]
        out = np.exp(th[0] + th[1] * np.log1p(-z) - th[2] * np.log(z) - th[3] * np.log(c[k] / xref))
        return out * (1.0 + th[4] * c[j] ** 2) if contact else out

    def sym(s, th):
        z = s[j] / s[k]
        out = sympy.exp(_F(th[0])) * (1 - z) ** _F(th[1]) * z ** (-_F(th[2])) * (s[k] / _F(xref)) ** (-_F(th[3]))
        return out * (1 + _F(th[4]) * s[j] ** 2) if contact else out

    z = d.cols[j] / d.cols[k]
    try:
        x = np.column_stack([np.log1p(-z), np.log(z), np.log(d.cols[k] / xref)])
        c0, a1, a2, a3 = _huber_loglinear(x, d.y)
        start = [float(c0), float(a1), float(-a2), float(-a3)]
    except ValueError:
        start = [float(np.log(np.median(d.y))), 8.0, 3.0, 3.0]
    starts = [start, [start[0], 8.0, 3.0, 3.0]]
    lb, ub = [-300.0, -20.0, -20.0, -20.0], [300.0, 80.0, 40.0, 20.0]
    if contact:
        qmax = 100.0 / float(np.max(d.cols[j]) ** 2)
        starts = [s + [q * qmax / 100.0] for s in starts for q in (0.1, 1.0)]
        lb, ub = lb + [0.0], ub + [qmax]
    return Term(f"dijet({j}/{k}{',contact' if contact else ''})", len(lb), f, sym, lb, ub, starts)


def t_powprod(d: Data) -> Term:
    names = d.names

    def f(c, th):
        return np.exp(th[0] + sum(th[i + 1] * np.log(c[n]) for i, n in enumerate(names)))

    def sym(s, th):
        out = sympy.exp(_F(th[0]))
        for i, n in enumerate(names):
            out = out * s[n] ** _F(th[i + 1])
        return out

    try:
        start = [float(v) for v in _huber_loglinear(np.column_stack([np.log(d.cols[n]) for n in names]), d.y)]
    except ValueError:
        start = [float(np.log(np.median(d.y)))] + [0.0] * len(names)
    k = len(names) + 1
    return Term("powprod", k, f, sym, [-300.0] + [-20.0] * len(names), [300.0] + [20.0] * len(names), [start])


_PEAK_SHAPES = {
    "gauss": (
        lambda x, M, w: np.exp(-((x - M) ** 2) / (2.0 * w**2)),
        lambda x, M, w: sympy.exp(-((x - M) ** 2) / (2 * w**2)),
    ),
    "relbw": (
        lambda x, M, w: (M * w) ** 2 / ((x**2 - M**2) ** 2 + (M * w) ** 2),
        lambda x, M, w: (M * w) ** 2 / ((x**2 - M**2) ** 2 + (M * w) ** 2),
    ),
}


def t_peak(
    v: str,
    lo: float,
    hi: float,
    shape: str,
    starts: list[list[float]],
    prod: str = "none",
    u: str | None = None,
    u_box: tuple[float, float] | None = None,
) -> Term:
    """A * shape(x_v; M, w) * production(x_u). Productions: none, exp_inv exp(-a(1/u - 1/u_hi)),
    power (u/u_hi)^a, tanh (1 + tanh((u - s0)/sw))/2."""
    L = hi - lo
    fnum, fsym = _PEAK_SHAPES[shape]
    lb, ub = [0.0, lo, L / 300.0], [INF, hi, L]
    if prod == "none":

        def pf(c, th):
            return 1.0

        def ps(s, th):
            return 1
    else:
        assert u is not None and u_box is not None
        ulo, uhi = u_box
        UL = uhi - ulo
        if prod == "exp_inv":
            delta = 1.0 / ulo - 1.0 / uhi

            def pf(c, th):
                return np.exp(-th[3] * (1.0 / c[u] - 1.0 / uhi))

            def ps(s, th):
                return sympy.exp(-_F(th[3]) * (1 / s[u] - _F(1.0 / uhi)))

            lb, ub = lb + [-20.0 / delta], ub + [100.0 / delta]
            extra = [[1.0 / delta], [3.0 / delta]]
        elif prod == "power":

            def pf(c, th):
                return (c[u] / uhi) ** th[3]

            def ps(s, th):
                return (s[u] / _F(uhi)) ** _F(th[3])

            lb, ub = lb + [-10.0], ub + [15.0]
            extra = [[1.0], [3.0]]
        else:

            def pf(c, th):
                return 0.5 * (1.0 + np.tanh((c[u] - th[3]) / th[4]))

            def ps(s, th):
                return (1 + sympy.tanh((s[u] - _F(th[3])) / _F(th[4]))) / 2

            lb, ub = lb + [ulo - UL / 2, UL / 200.0], ub + [uhi + UL / 2, 2.0 * UL]
            extra = [[ulo + 0.35 * UL, 0.07 * UL], [ulo + 0.6 * UL, 0.07 * UL]]
        starts = [s + e for s in starts for e in extra]

    def f(c, th):
        return th[0] * fnum(c[v], th[1], th[2]) * pf(c, th)

    def sym(s, th):
        return _F(th[0]) * fsym(s[v], _F(th[1]), _F(th[2])) * ps(s, th)

    return Term(f"{shape}({v})*{prod}({u or ''})", len(lb), f, sym, lb, ub, starts)


# ------------------------------------------------------------------------------------------------------------------
# Fitting
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class Fit:
    terms: list[Term]
    theta: np.ndarray
    bic: float
    chi2: float
    n: int

    @property
    def k(self) -> int:
        return len(self.theta)

    def predict(self, cols: dict[str, np.ndarray]) -> np.ndarray:
        return _evaluate(self.terms, cols, self.theta)

    def expr(self, names: Sequence[str]) -> sympy.Expr:
        syms = {n: sympy.Symbol(n) for n in names}
        out, i = sympy.Integer(0), 0
        for t in self.terms:
            out = out + t.sym(syms, self.theta[i : i + t.n])
            i += t.n
        return out


def _evaluate(terms: Sequence[Term], cols: dict[str, np.ndarray], theta: np.ndarray) -> np.ndarray:
    out, i = 0.0, 0
    # Overflow to inf is allowed (such candidates are rejected as non-finite); invalid operations must not happen.
    with np.errstate(over="ignore", under="ignore"):
        for t in terms:
            out = out + t.f(cols, theta[i : i + t.n])
            i += t.n
    return np.broadcast_to(np.asarray(out, dtype=float), _ones(cols).shape)


def _subset(cols: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in cols.items()}


class Fitter:
    """Fits candidate forms to one Data set and checks they stay finite (and positive) on extrap_region."""

    def __init__(self, spec: LabSpec, d: Data, mask: np.ndarray | None = None):
        self.d = d
        self.mask = np.ones(len(d.y), bool) if mask is None else mask
        pts = region_points(spec, "extrap")
        self.extrap = {n: np.array([p[n] for p in pts]) for n in d.names}

    def fit(self, terms: list[Term], starts: list[np.ndarray] | None = None, loss: str = "linear") -> Fit | None:
        idx = np.flatnonzero(self.mask)
        k = sum(t.n for t in terms)
        if len(idx) < k + 2:
            return None
        lb = np.concatenate([t.lb for t in terms])
        ub = np.concatenate([t.ub for t in terms])
        if starts is None:
            combos = list(itertools.product(*(t.p0s for t in terms)))
            step = max(1, math.ceil(len(combos) / MAX_STARTS))
            starts = [np.concatenate(c) for c in combos[::step]]
        cols = _subset(self.d.cols, idx)
        y, sig = self.d.y[idx], self.d.sigma[idx]

        def model(_x, *th):
            return np.clip(_evaluate(terms, cols, np.asarray(th)), -FIT_CLIP, FIT_CLIP)

        best = None
        inner = _bounds(terms)
        for p0 in starts:
            p0 = np.clip(np.asarray(p0, float), *inner)
            if not np.all(np.isfinite(_evaluate(terms, cols, p0))):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", OptimizeWarning)
                    theta, _ = curve_fit(
                        model,
                        idx.astype(float),
                        y,
                        p0=p0,
                        sigma=sig,
                        absolute_sigma=True,
                        bounds=(lb, ub),
                        method="trf",
                        loss=loss,
                        f_scale=3.0,
                        x_scale="jac",
                        max_nfev=MAX_NFEV_PER_PARAM * k,
                    )
            except RuntimeError:
                theta = p0  # no convergence within max_nfev: the start itself is still a candidate
            except (ValueError, OptimizeWarning, FloatingPointError):
                continue
            pred = _evaluate(terms, cols, np.asarray(theta))
            if not np.all(np.isfinite(pred)):
                continue
            chi2 = float(np.sum(np.minimum(((y - pred) / sig) ** 2, CHI_CAP)))
            if best is None or chi2 < best[1]:
                best = (theta, chi2)
            if chi2 < GOOD_FIT * (len(idx) - k):
                break
        if best is None:
            return None
        theta, chi2 = best
        ext = _evaluate(terms, self.extrap, theta)
        if not np.all(np.isfinite(ext)) or (self.d.positive and np.any(ext <= 0)):
            return None
        return Fit(terms, np.asarray(theta), chi2 + k * math.log(len(idx)), chi2, len(idx))


def _var_info(d: Data, spec: LabSpec) -> dict[str, tuple[float, float]]:
    box = _box(spec)
    return {n: box[n] for n in d.names if box[n][1] > box[n][0]}


_STRETCH_K = np.linspace(0.15, 1.5, 10)
_TAIL_P = np.geomspace(0.3, 8.0, 12)
MAX_NFEV_PER_PARAM = 30  # starts come from variable projection, so a good fit converges well within this
MAX_EXPS = 4  # longest sum of exponentials in the base library
_RATE_GRID = np.geomspace(0.01, 300.0, 36)  # decay rates times the train span L


def _expsum_starts(
    x: np.ndarray, y: np.ndarray, sigma: np.ndarray, r: float, L: float, keep: int = 3
) -> dict[int, list[np.ndarray]]:
    """Variable projection for c + sum_i a_i exp(-k_i (x - r)): amplitudes by weighted least squares, rates by grid.

    One and two rates are searched exhaustively; longer sums add one rate at a time to the best shorter one.
    Returns n -> the `keep` best [a_1, k_1, ..., a_n, k_n, c], starts for curve_fit.
    """
    w = 1.0 / sigma
    rates = _RATE_GRID / L
    basis = np.exp(-np.outer(x - r, rates))  # (points, grid)

    def solve(idx: tuple[int, ...]) -> tuple[float, np.ndarray]:
        m = np.column_stack([basis[:, list(idx)], np.ones_like(x)]) * w[:, None]
        coef, *_ = np.linalg.lstsq(m, y * w, rcond=None)
        return float(np.sum((m @ coef - y * w) ** 2)), coef

    out: dict[int, np.ndarray] = {}
    best: tuple[int, ...] = ()
    for n in range(1, MAX_EXPS + 1):
        if len(x) < 2 * n + 3:
            break
        if n <= 2:
            combos = list(itertools.combinations(range(len(rates)), n))
        else:
            combos = [tuple(sorted((*best, j))) for j in range(len(rates)) if j not in best]
        scored = sorted(((solve(c), c) for c in combos), key=lambda s: s[0][0])[:keep]
        best = scored[0][1]
        out[n] = [
            np.array([v for i, j in enumerate(c) for v in (coef[i], rates[j])] + [coef[-1]]) for (_, coef), c in scored
        ]
    return out


def _expsum_terms(v: str, lo: float, L: float, amp: float, starts: list[np.ndarray]) -> list[Term]:
    """n exponentials plus a constant whose joint starts are the given full parameter vectors."""
    n = (len(starts[0]) - 1) // 2
    terms = [t_exp(v, lo, L, amp) for _ in range(n)] + [t_const(0.0)]
    # Starts must stay joint (not a product over terms), so the first term carries the whole vector.
    terms[0].p0s = [list(s) for s in starts]
    for t in terms[1:]:
        t.p0s = [[]]
    return terms


def _shape_terms(term: Term, d: Data, grid: list[tuple[float, float]], keep: int = 3) -> list[Term]:
    """`term` plus a constant, started by variable projection: amplitude and constant by weighted least squares
    for every (shape parameter 1, shape parameter 2) on the grid, keeping the `keep` best as joint starts."""
    w = 1.0 / d.sigma
    scored = []
    for a, b in grid:
        with np.errstate(over="ignore", under="ignore"):
            col = term.f(d.cols, np.array([1.0, a, b]))
        if not np.all(np.isfinite(col)):
            continue
        m = np.column_stack([col, np.ones_like(col)]) * w[:, None]
        coef, *_ = np.linalg.lstsq(m, d.y * w, rcond=None)
        scored.append((float(np.sum((m @ coef - d.y * w) ** 2)), [coef[0], a, b, coef[1]]))
    scored.sort(key=lambda s: s[0])
    const = t_const(0.0)
    if scored:
        term.p0s = [s[1] for s in scored[:keep]]
        const.p0s = [[]]
    return [term, const]


def _bases(spec: LabSpec, d: Data) -> list[list[Term]]:
    """Base forms. The library is restricted by spec.domain (never by family): decay sees sums of exponentials,
    stretched exponentials and power tails; collider sees smooth falling spectra; any other domain sees all of it.
    """
    ext = _box_union(spec)
    amp = float(np.max(np.abs(d.y))) or 1.0
    floor = float(np.min(d.y))
    decay, collider = spec.domain == "decay", spec.domain == "collider"
    out: list[list[Term]] = [[t_const(float(np.median(d.y)))]]
    one_input = len(d.names) == 1
    for v, (lo, hi) in _var_info(d, spec).items():
        L = hi - lo
        c = t_const(0.5 * floor if d.positive else float(np.median(d.y)))
        if one_input and not collider:
            for starts in _expsum_starts(d.cols[v], d.y, d.sigma, lo, L).values():
                out.append(_expsum_terms(v, lo, L, amp, starts))
            taus = np.geomspace(0.02, 50.0, 16) * L
            # Fractional powers are anchored at the lowest value the input takes in train or extrap, so their
            # base is never negative wherever the candidate is evaluated.
            r0 = min(lo, ext[v][0])
            out.append(_shape_terms(t_stretched(v, r0, L, amp), d, [(t, k) for t in taus for k in _STRETCH_K]))
            t0s = np.geomspace(1e-3, 100.0, 16) * L
            out.append(_shape_terms(t_ptail(v, r0, L, amp), d, [(t, p) for t in t0s for p in _TAIL_P]))
            if not decay:
                out.append([t_logistic(v, lo, hi, amp), c])
        elif not collider:
            out.append([t_exp(v, lo, L, amp), c])
        if ext[v][0] > 0 and not decay:
            xm = math.sqrt(lo * hi) if lo > 0 else hi / 2
            out += [[t_power(v, xm, float(np.median(d.y)))], [t_power(v, xm, float(np.median(d.y))), c]]
    if d.positive and len(d.names) >= 2 and not decay:
        if all(ext[n][0] > 0 for n in d.names):
            out.append([t_powprod(d)])
        for j, k in itertools.permutations(d.names, 2):
            if ext[j][0] > 0 and ext[k][0] > 0 and ext[j][1] / ext[k][0] < 1.0:
                out += [[t_dijet(j, k, d, False)], [t_dijet(j, k, d, True)]]
    return out


def _box_union(spec: LabSpec) -> dict[str, tuple[float, float]]:
    """Range of each input over train and extrap regions together."""
    box = _box(spec)
    out = {}
    for n, (lo, hi) in box.items():
        elo, ehi = spec.extrap_region.get(n, (lo, hi))
        out[n] = (min(lo, float(elo)), max(hi, float(ehi)))
    return out


def _exp_addition_starts(x: np.ndarray, res: np.ndarray, r: float, L: float, keep: int = 2) -> list[list[float]]:
    """Starts [a, k] for one extra exponential: the grid rates whose single-column fit to the residual is best."""
    basis = np.exp(-np.outer(x - r, _RATE_GRID / L))
    amps = basis.T @ res / np.maximum(np.sum(basis**2, axis=0), 1e-300)
    gain = amps**2 * np.sum(basis**2, axis=0)
    return [[float(amps[j]), float(_RATE_GRID[j] / L)] for j in np.argsort(-gain)[:keep]]


def _additions(spec: LabSpec, d: Data, fitter: Fitter, cur: Fit) -> Fit | None:
    """Best single extra term (exponential, or peak outside decay) on top of `cur`, warm-started from cur."""
    idx = np.flatnonzero(fitter.mask)
    cols = _subset(d.cols, idx)
    res = (d.y[idx] - cur.predict(cols)) / d.sigma[idx]
    amp = float(np.max(np.abs(d.y[idx] - cur.predict(cols)))) or 1.0
    ext = _box_union(spec)
    found: list[Fit] = []

    def extend(term: Term) -> Fit | None:
        starts = [np.concatenate([cur.theta, p]) for p in term.p0s][:MAX_STARTS]
        return fitter.fit([*cur.terms, term], starts)

    vars_ = _var_info(d, spec)
    for v, (lo, hi) in vars_.items():
        L = hi - lo
        if spec.domain != "collider":
            term = t_exp(v, lo, L, amp)
            # res * sigma is the residual in data units.
            term.p0s = _exp_addition_starts(cols[v], res * d.sigma[idx], lo, L)
            if f := extend(term):
                found.append(f)
        if spec.domain == "decay":
            continue
        # Peak start positions: the two largest positive residuals at distinct places.
        order = np.argsort(-res)
        locs: list[float] = []
        for i in order:
            x = float(cols[v][i])
            if res[i] > 0 and all(abs(x - q) > L / 20 for q in locs):
                locs.append(x)
            if len(locs) == 2:
                break
        if not locs:
            continue
        peak_starts = [[amp, m, w * L] for m in locs for w in (0.03, 0.1)]
        best_peak = None
        for shape in _PEAK_SHAPES:
            if shape == "relbw" and lo <= 0:
                continue
            f = extend(t_peak(v, lo, hi, shape, peak_starts))
            if f and (best_peak is None or f.bic < best_peak[0].bic):
                best_peak = (f, shape)
        if best_peak is None:
            continue
        found.append(best_peak[0])
        f0, shape = best_peak
        base_th = f0.theta[: cur.k]
        peak_th = list(f0.theta[cur.k :])
        for u, ubox in vars_.items():
            if u == v:
                continue
            for prod in ("exp_inv", "power", "tanh"):
                if prod in ("exp_inv", "power") and ext[u][0] <= 0:
                    continue
                term = t_peak(v, lo, hi, shape, [peak_th], prod, u, ubox)
                starts = [np.concatenate([base_th, p]) for p in term.p0s]
                f = fitter.fit([*cur.terms, term], starts)
                if f:
                    found.append(f)
    return min(found, key=lambda f: f.bic) if found else None


def search(spec: LabSpec, d: Data, mask: np.ndarray | None = None) -> Fit | None:
    """Fit the base library, then greedily add terms to the two best bases while BIC improves.

    In decay, a sum of exponentials is never extended: the library already holds sums of up to MAX_EXPS terms.
    """
    fitter = Fitter(spec, d, mask)
    fits = [f for b in _bases(spec, d) if (f := fitter.fit(b))]
    if not fits:
        return None
    fits.sort(key=lambda f: f.bic)
    best = fits[0]
    for start in fits[:2]:
        if spec.domain == "decay" and all(t.name.startswith(("exp", "const")) for t in start.terms):
            continue
        cur = start
        for _ in range(ADD_ROUNDS):
            nxt = _additions(spec, d, fitter, cur)
            if nxt is None or nxt.bic > cur.bic - ADD_MIN_GAIN:
                break
            cur = nxt
        if cur.bic < best.bic:
            best = cur
    return best


class _FormRegressor(RegressorMixin, BaseEstimator):
    """Wraps one fitted form for RANSACRegressor. X holds point indices; the target is y / sigma."""

    def __init__(self, terms=None, theta0=None, cols=None, sigma=None):
        self.terms = terms
        self.theta0 = theta0
        self.cols = cols
        self.sigma = sigma

    def fit(self, X, y):
        idx = X[:, 0].astype(int)
        cols = _subset(self.cols, idx)
        sig = self.sigma[idx]
        lb = np.concatenate([t.lb for t in self.terms])
        ub = np.concatenate([t.ub for t in self.terms])

        def model(_x, *th):
            return np.clip(_evaluate(self.terms, cols, np.asarray(th)), -FIT_CLIP, FIT_CLIP) / sig

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                self.theta_, _ = curve_fit(
                    model,
                    idx.astype(float),
                    y,
                    p0=self.theta0,
                    bounds=(lb, ub),
                    method="trf",
                    x_scale="jac",
                    max_nfev=100 * len(self.theta0),
                )
        except (RuntimeError, ValueError, OptimizeWarning):
            self.theta_ = np.asarray(self.theta0)
        return self

    def predict(self, X):
        idx = X[:, 0].astype(int)
        out = _evaluate(self.terms, _subset(self.cols, idx), self.theta_) / self.sigma[idx]
        return np.where(np.isfinite(out), out, 1e30)


def ransac_inliers(d: Data, fit: Fit) -> np.ndarray:
    """RANSAC around the chosen form: inliers are points within 4 standard errors of a consensus fit."""
    n = len(d.y)
    if n < fit.k + 4:
        return np.ones(n, bool)
    est = _FormRegressor(fit.terms, np.clip(fit.theta, *_bounds(fit.terms)), d.cols, d.sigma)
    ransac = RANSACRegressor(
        estimator=est, min_samples=max(fit.k + 2, int(0.6 * n)), residual_threshold=4.0, max_trials=12, random_state=0
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # RANSAC's notes on skipped or invalid trials
            ransac.fit(np.arange(n, dtype=float)[:, None], d.y / d.sigma)
    except ValueError:
        return np.ones(n, bool)
    mask = np.asarray(ransac.inlier_mask_, bool)
    return mask if mask.sum() >= fit.k + 2 else np.ones(n, bool)


def _bounds(terms: Sequence[Term]) -> tuple[np.ndarray, np.ndarray]:
    """Bounds pulled slightly inward, so a clipped start is strictly feasible for curve_fit."""
    lb = np.concatenate([t.lb for t in terms]).astype(float)
    ub = np.concatenate([t.ub for t in terms]).astype(float)
    finite = np.isfinite(lb) & np.isfinite(ub)
    span = np.where(finite, np.where(finite, ub, 0.0) - np.where(finite, lb, 0.0), 1.0)
    return lb + 1e-9 * span, ub - 1e-9 * span


# ------------------------------------------------------------------------------------------------------------------
# Flags, confidence, entry points
# ------------------------------------------------------------------------------------------------------------------
def flag_readings(agg: Aggregate, names: Sequence[str], fit: Fit | None) -> list[str]:
    """Ids of readings far from the reference: the cross-instrument vote, or the fitted law at chaotic points."""
    flagged = []
    for (p, inst), cell in agg.cells.items():
        sd = agg.noise[(p, inst)]
        ref = agg.vote[p]
        if fit is not None and p in agg.chaotic:
            ref = float(fit.predict({n: np.array([agg.points[p][n]]) for n in names})[0])
        tol = max(FLAG_SIGMAS * sd, 0.02 * abs(ref))
        bias = agg.biased.get(inst)
        for rid, value in cell:
            dev = value - ref
            if abs(dev) > tol or (bias is not None and dev * bias > 2.0 * sd):
                flagged.append(rid)
    return flagged


def _confidence(fit: Fit | None, n_in: int, n_all: int) -> float:
    if fit is None:
        return 0.05
    dof = max(fit.n - fit.k, 1)
    red = fit.chi2 / dof
    if n_in < 2 * fit.k + 2:
        return 0.35 if red < 3 else 0.2
    if red < 2.0 and n_in >= 0.8 * n_all:
        return 0.8
    return 0.55 if red < 5.0 else 0.25


def play(spec: LabSpec, budget: int | None = None, *, lab=None):
    """Run the baseline in a fresh Episode and submit; returns the Episode (ep.submission, ep.score())."""
    if budget is not None and budget != spec.experiment_budget:
        spec = replace(spec, experiment_budget=int(budget))
    ep = Episode(spec, lab)
    points, obs = _collect(ep, spec, spec.experiment_budget)
    names = [v.name for v in spec.inputs]
    if not obs:
        ep.submit("0", [], 0.0)
        return ep
    agg = aggregate(spec, points, obs)
    d = _fit_data(spec, agg)
    fit = search(spec, d)
    n_in = len(d.y)
    if fit is not None:
        mask = ransac_inliers(d, fit)
        n_in = int(mask.sum())
        if not mask.all():
            refit = Fitter(spec, d, mask).fit(fit.terms, [fit.theta])
            fit = refit or fit
    law = str(fit.expr(names)) if fit is not None else str(float(np.median(d.y)))
    ep.submit(law, flag_readings(agg, names, fit), _confidence(fit, n_in, len(d.y)))
    return ep


def run_baseline(spec: LabSpec, budget: int | None = None, *, lab=None) -> Submission:
    """The non-LLM baseline's submission for one episode (budget defaults to the spec's experiment budget)."""
    return play(spec, budget, lab=lab).submission


def oracle_budget(spec: LabSpec) -> int:
    """Query budget of the identifiability oracle: a dense design on every instrument."""
    return len(spec.instruments) * ORACLE_POINTS.get(len(spec.inputs), ORACLE_POINTS[2])


ORACLE_STARTS = 5  # least-squares starts: the true parameters, then times lognormal(0, ORACLE_JITTER) factors
ORACLE_JITTER = 0.5
ORACLE_NFEV_PER_PARAM = 60
ORACLE_FIXED_INT = 4  # integer constants up to this size (exponents, the 1 in 1 + t/t0) stay fixed in the template


def law_template(spec: LabSpec) -> tuple[sympy.Expr, list[sympy.Symbol], np.ndarray]:
    """spec.law with every float constant replaced by a free parameter (small integers stay fixed).

    Returns the template, its parameter symbols and their true values.
    """
    names = [v.name for v in spec.inputs]
    expr = parse_law(spec.law, names)
    consts = sorted(
        (f for f in expr.atoms(sympy.Float) if not (float(f).is_integer() and abs(float(f)) <= ORACLE_FIXED_INT)),
        key=float,
    )
    params = [sympy.Symbol(f"_p{i}") for i in range(len(consts))]
    return expr.xreplace(dict(zip(consts, params, strict=True))), params, np.array([float(c) for c in consts])


def oracle_recovers(spec: LabSpec, budget: int | None = None, *, lab=None) -> bool:
    """Identifiability check: does the data a careful agent can collect determine the law?

    Unlike the baseline this may use the law's structure. Every float constant of spec.law becomes a free
    parameter; the data are a dense design over train_region on every instrument with maximum repeats, reduced to
    the robust consensus (cell medians, cross-instrument vote without biased instruments, chaotic points dropped),
    using only what an agent sees. scipy least_squares with a soft-L1 loss (on log residuals for positive data) fits
    the parameters from the truth and from perturbed starts; True if the lowest-cost fit's law score on
    extrap_region reaches SUCCESS_THRESHOLD. A failure means some other parameter set fits the data at least as well
    and extrapolates differently, so the data do not determine the law.
    """
    return oracle_play(spec, budget, lab=lab)[2]


def oracle_play(spec: LabSpec, budget: int | None = None, *, lab=None) -> tuple[Episode, sympy.Expr | None, bool]:
    """The oracle of oracle_recovers, run in an Episode with `budget` runs (default oracle_budget).

    Returns the episode that collected the data (nothing submitted), the lowest-cost fitted law (spec.law's
    template with the fitted constants; None when no start could be fitted) and oracle_recovers' verdict.
    """
    budget = budget or oracle_budget(spec)
    if budget != spec.experiment_budget:
        spec = replace(spec, experiment_budget=int(budget))
    names = [v.name for v in spec.inputs]
    template, params, true_theta = law_template(spec)
    ep = Episode(spec, lab)
    points, obs = _collect(ep, spec, budget)
    if not obs:
        return ep, None, False
    d = _fit_data(spec, aggregate(spec, points, obs))
    syms = [*(sympy.Symbol(n) for n in names), *params]
    fn = sympy.lambdify(syms, template, modules="numpy")
    grad_fn = sympy.lambdify(syms, [sympy.diff(template, p) for p in params], modules="numpy", cse=True)
    cols = [d.cols[n] for n in names]
    ext_pts = region_points(spec, "extrap")
    ext_cols = [np.array([p[n] for p in ext_pts]) for n in names]
    truth = true_values(spec, None, ext_pts)
    scale = np.where(true_theta != 0, np.abs(true_theta), 1.0)

    def predict(c: list[np.ndarray], u: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            out = np.asarray(fn(*c, *(u * scale)), dtype=float)
        return np.broadcast_to(out, c[0].shape)

    rel = d.sigma / np.abs(d.y)

    def resid(u: np.ndarray) -> np.ndarray:
        pred = predict(cols, u)
        if d.positive:
            # Log residuals in units of sigma: far better conditioned for amplitudes and exponents of power laws.
            with np.errstate(all="ignore"):
                r = np.log(np.where(pred > 0, pred, 1e-300) / d.y) / rel
        else:
            r = (pred - d.y) / d.sigma
        return np.where(np.isfinite(r), r, 1e6)

    def jac(u: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            th = u * scale
            g = np.column_stack([np.broadcast_to(np.asarray(v, float), d.y.shape) for v in grad_fn(*cols, *th)])
            g = g * scale
            if d.positive:
                pred = predict(cols, u)
                g = np.where((pred > 0)[:, None], g / (pred * rel)[:, None], 0.0)
            else:
                g = g / d.sigma[:, None]
        return np.where(np.isfinite(g), g, 0.0)

    u_true = true_theta / scale
    if not len(params):
        recovers = float(np.mean(pointwise_law_score(predict(ext_cols, u_true), truth))) >= SUCCESS_THRESHOLD
        return ep, template, bool(recovers)
    rng = np.random.default_rng([spec.seed, 7_211])
    best = None
    for i in range(ORACLE_STARTS):
        # Start 0 refines the truth; the perturbed starts look for competing minima with a lower cost.
        u0 = u_true * (np.exp(rng.normal(0.0, ORACLE_JITTER, len(params))) if i else 1.0)
        if not np.all(np.isfinite(resid(u0))):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = least_squares(
                resid,
                u0,
                jac=jac,
                loss="soft_l1",
                f_scale=3.0,
                x_scale="jac",
                max_nfev=ORACLE_NFEV_PER_PARAM * len(params),
            )
        chi2 = float(np.sum(np.minimum(fit.fun**2, CHI_CAP)))
        if best is None or chi2 < best[0]:
            best = (chi2, fit.x)
    if best is None:
        return ep, None, False
    pred = predict(ext_cols, best[1])
    recovers = bool(np.all(np.isfinite(pred)) and np.mean(pointwise_law_score(pred, truth)) >= SUCCESS_THRESHOLD)
    fitted = template.xreplace({p: _F(float(v)) for p, v in zip(params, best[1] * scale, strict=True)})
    return ep, fitted, recovers
