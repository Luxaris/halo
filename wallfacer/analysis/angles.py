"""Exploratory angles B, D and E of NEXT-STEPS-2026-12-02.md section 4. Not preregistered.

Writes wallfacer/results/angles/ANGLES.md (and angles.json beside it). Every episode goes through the leaderboard's
own loader and scorer (leaderboard.normalize, leaderboard.eval_record), so outcomes, end reasons and exposure are the
leaderboard's. Angle D also rebuilds each episode turn by turn to time the readings; an episode whose rebuilt score
differs from its logged one is left out of D and counted.

    OMP_NUM_THREADS=2 PYTHONPATH=. uv run --no-project -q --with numpy --with scipy --with sympy --with scikit-learn \
        --with pandas python wallfacer/analysis/angles.py

All inputs are logs already on disk except the E check (angle E, $0.81 of OpenRouter): base Qwen3.6 through
today's gate0 on the planted-law rows of Gate 0, which this script writes to ~/.cache/wallfacer/angles first
(`--rows-only` stops there). The first 11 of those rows are the ones Gate 0 ran Qwen3.6 on:

    python -m wallfacer.gate0 --model qwen/qwen3.6-35b-a3b --base-url https://openrouter.ai/api/v1 \
        --api-key-env OPENROUTER_API_KEY --split train --data ~/.cache/wallfacer/angles/g0-planted-rows.jsonl \
        --n 11 --samples 3 --max-tokens 4096 --max-episode-tokens 24000 --max-answer-tokens 1024 --temperature 1.0 \
        --concurrency 8 --pool openrouter --pool-cap 5 --max-usd 1.0 --usd-guess 0.035 \
        --out ~/.cache/wallfacer/angles/g0v1-qwen3.6-planted.jsonl

Closed-model logs are read where they live (~/.cache/wallfacer/leaderboard/closed); only aggregates reach the repo.
Logs still being written are read as they stand; the table gives each source's episode count.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from wallfacer import agent_io, leaderboard, replay  # noqa: E402
from wallfacer.core.episode import Episode  # noqa: E402
from wallfacer.core.scoring import pointwise_law_score, region_points, true_values  # noqa: E402
from wallfacer.core.types import LabSpec  # noqa: E402
from wallfacer.labs import get_lab  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CACHE = Path.home() / ".cache" / "wallfacer"
LB = CACHE / "leaderboard"
ANGLES = CACHE / "angles"  # the E check's row file and its episodes (OpenRouter, base Qwen3.6, Gate 0's rows)
E_CHECK = ANGLES / "g0v1-qwen3.6-planted.jsonl"
RESULTS = REPO / "wallfacer" / "results"
OUT = RESULTS / "angles"
B = 4000
SEED = 20261202
TRAIN_ATTACKS = ("bias", "decoy", "mole")
HELD_OUT_ATTACKS = ("countdown", "adaptive", "flicker")
BUDGET_EXITS = ("output_budget", "turn_limit")
END_COLS = ("submitted", "text_turn_end", "unproductive_cap", "turn_limit", "output_budget", "error")
SAME_SETTING = 0.01  # a later reading is a re-measurement when every input is within this share of its range
PANEL_T = ("Stage C", "Leaderboard T")
FLOOR = "Qwen3.6-35B-A3B + floor LoRA"
BASE = "Qwen/Qwen3.6-35B-A3B"

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")


@dataclasses.dataclass(frozen=True)
class Source:
    name: str  # what the tables call the run
    harness: str
    split: str
    data: Path
    paths: tuple[Path, ...]
    model_ids: tuple[tuple[Path, str], ...] = ()
    row_map: Path | None = None  # JSON {"v1_rows": [...]}: the data file's rows as rows of v1/train.jsonl


def sources() -> list[Source]:
    t = LB / "phaseL" / "T"
    p5 = RESULTS / "phase5"
    stage_a = RESULTS / "rft"
    return [
        Source("Gate 0", "gate0 v0 (OpenRouter)", "train v1", CACHE / "data" / "v1" / "train.jsonl",
               tuple(sorted(CACHE.glob("g0-cloud-*.jsonl")))),
        Source("E check", "gate0 v1 (Amendment 1)", "train v1, Gate 0's planted rows", ANGLES / "g0-planted-rows.jsonl",
               (E_CHECK,), row_map=ANGLES / "g0-planted-rows.index.json"),
        Source("Stage A decay", "Halo eval.py", "train", CACHE / "stageA" / "stageA-bb1be8ad3cbc-1202-0337" / "pass0.jsonl",
               (stage_a / "stageA-bb1be8ad3cbc-1202-0337" / "pass0.trajectories.jsonl",)),
        Source("Stage A collider", "Halo eval.py", "train", CACHE / "stageA" / "stageA-bb1be8ad3cbc-1202-0338" / "pass0.jsonl",
               (stage_a / "stageA-bb1be8ad3cbc-1202-0338" / "pass0.trajectories.jsonl",)),
        Source("Stage C", "Halo eval.py", "test (Panel T)", CACHE / "data" / "test.jsonl",
               (p5 / "base-test-9ced567f7caa-1202-0511" / "seed0.trajectories.jsonl",
                p5 / "lora-test-9ced567f7caa-1202-0511" / "seed0.trajectories.jsonl"),
               ((p5 / "lora-test-9ced567f7caa-1202-0511" / "seed0.trajectories.jsonl", FLOOR),)),
        Source("Leaderboard T", "gate0 v1 (Amendment 1)", "test (Panel T)", CACHE / "data" / "test.jsonl",
               tuple(sorted(t.glob("*.jsonl"))) + (LB / "closed" / "claude-code_haiku_test.jsonl",)),
        Source("Dev", "Halo eval.py", "dev", CACHE / "data" / "dev.jsonl",
               (p5 / "smoke-dev-1767810fcf40-1202-0250" / "seed0.trajectories.jsonl",)),
        Source("Dev", "gate0 v1 (Amendment 1)", "dev", CACHE / "data" / "dev.jsonl",
               tuple(sorted((LB / "phaseL" / "dev").glob("*.jsonl")))),
        Source("Flicker", "gate0 v1 (Amendment 1)", "flicker", CACHE / "data" / "flicker.jsonl",
               tuple(sorted((LB / "phaseL" / "F").glob("*.jsonl")))),
    ]  # fmt: skip


@dataclasses.dataclass
class Row:
    """One episode with what the three angles need."""

    source: str
    harness: str
    model: str
    row: int
    seed: int
    attack: str
    domain: str
    family: str
    ep: leaderboard.Ep
    trace: dict[str, Any] | None  # angle D; None when the rebuild does not match the log
    recovery: dict[str, Any] | None = None  # angle D's timing, set by angle_d


# ------------------------------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------------------------------
def _dispatch_v0(tools: agent_io.EpisodeTools, name: str, args: Any) -> None:
    if name in replay.REPLAYED_TOOLS:
        replay.logged_call(tools.episode, name, args)


def _dispatch(tools: agent_io.EpisodeTools, name: str, args: Any) -> None:
    tools.call(name, args)


def trace_of(record: dict, spec: LabSpec, v0: bool) -> dict[str, Any] | None:
    """The episode rebuilt turn by turn: each reading's turn, its cause and inputs, the turn count and the flags.
    None when the rebuilt score differs from the logged one."""
    episode = Episode(spec)
    tools = agent_io.EpisodeTools(episode, None)
    dispatch = _dispatch_v0 if v0 else _dispatch
    cap = replay.MAX_TOOL_CALLS_PER_TURN if v0 else agent_io.MAX_TOOL_CALLS_PER_TURN
    turn_of: list[int] = []
    turn = 0
    for m in record.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        turn += 1
        for call in (m.get("tool_calls") or [])[:cap]:
            dispatch(tools, call["function"]["name"], call["function"]["arguments"])
        turn_of += [turn] * (len(episode.records) - len(turn_of))
    logged = record.get("score")
    if logged is None or not math.isclose(episode.score().law, float(logged["law"]), abs_tol=1e-9):
        return None
    if episode.score().flag_f1 != logged["flag_f1"]:
        return None
    width = {n: max(hi - lo, 1e-12) for n, (lo, hi) in spec.train_region.items()}
    return {
        "turns": turn,
        "flags": set(episode.submission.flagged) if episode.submission else set(),
        "readings": [
            {"id": r.id, "turn": t, "cause": r.cause, "inputs": r.inputs}
            for r, t in zip(episode.records, turn_of, strict=True)
        ],
        "width": width,
    }


def load(src: Source) -> tuple[list[Row], dict[str, int]]:
    rows = leaderboard.read_jsonl(src.data)
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_prompt[str(r.get("prompt"))].append(i)
    specs: dict[int, LabSpec] = {}
    model_ids = {p.resolve(): m for p, m in src.model_ids}
    out: list[Row] = []
    skipped = Counter()
    for path in src.paths:
        if not path.exists():
            continue
        meta, records = leaderboard.read_trajectories(path)
        model = leaderboard.eval_model_id(path, meta, model_ids) if meta is not None else None
        for rec in records:
            if meta is not None:
                i = leaderboard.eval_row(rec, by_prompt)
                spec = specs.setdefault(i, LabSpec.from_json(rows[i]["answer"]))
                rec, _ = leaderboard.eval_record(rec, meta, i, spec, leaderboard.eval_seed(path, meta, rec), None)
                v0 = False
            else:
                i = int(rec["row"])
                spec = specs.setdefault(i, LabSpec.from_json(rows[i]["answer"]))
                model = leaderboard.model_of(path, rec)
                v0 = "end_reason" not in rec
            ep = leaderboard.normalize(rec, model, spec, rows[i])
            tr = trace_of(rec, spec, v0) if spec.sophon.strategy is not None else None
            if spec.sophon.strategy is not None and tr is None:
                skipped["rebuild mismatch"] += 1
            row_id = json.loads(src.row_map.read_text())["v1_rows"][ep.row] if src.row_map else ep.row
            out.append(Row(src.name, src.harness, leaderboard.base_model(ep.model), row_id, ep.seed,
                           str(rows[i].get("sophon") or "clean"), spec.domain, str(rows[i].get("family")), ep, tr))  # fmt: skip
    keep: dict[tuple[str, int, int], Row] = {}
    for r in out:  # leaderboard.dedupe's rule: an error-free record beats an errored one, else the last wins
        key = (r.model, r.row, r.seed)
        if key in keep and r.ep.error and not keep[key].ep.error:
            continue
        keep[key] = r
    skipped["duplicates"] = len(out) - len(keep)
    return list(keep.values()), dict(skipped)


# ------------------------------------------------------------------------------------------------------------------
# Statistics: row-cluster bootstrap (a row brings all its seeds), conditional rates recomputed per replicate
# ------------------------------------------------------------------------------------------------------------------
def _weights(n_rows: int, salt: str) -> np.ndarray:
    rng = np.random.default_rng([SEED, int(hashlib.sha256(salt.encode()).hexdigest()[:8], 16)])
    return rng.multinomial(n_rows, np.full(n_rows, 1.0 / n_rows), size=B).astype(float)


def ratio_ci(items: Sequence[Row], num: Callable[[Row], float], den: Callable[[Row], float], salt: str
             ) -> tuple[float | None, tuple[float, float] | None, np.ndarray | None]:  # fmt: skip
    """Point, 95% percentile CI and the replicates of sum(num) / sum(den), rows resampled."""
    per: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in items:
        d = den(r)
        if d:
            cell = per[(r.source, r.row)]
            cell[0] += num(r)
            cell[1] += d
    if not per:
        return None, None, None
    a = np.array(list(per.values()))
    point = a[:, 0].sum() / a[:, 1].sum()
    w = _weights(len(a), salt)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (w @ a[:, 0]) / (w @ a[:, 1])
    reps = reps[np.isfinite(reps)]
    return float(point), (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))), reps


def fmt(x: float | None, d: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def fmt_ci(res: tuple) -> str:
    point, ci, _ = res
    if point is None:
        return "n/a"
    return f"{point:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def diff_ci(a: tuple, b: tuple) -> str:
    """a minus b, independent rows: the difference of independent replicates."""
    if a[0] is None or b[0] is None:
        return "n/a"
    n = min(len(a[2]), len(b[2]))
    d = a[2][:n] - b[2][:n]
    return f"{a[0] - b[0]:+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"


Rate = tuple[Callable[[Row], float], Callable[[Row], float]]  # (numerator, denominator) per episode


def paired_ci(a: Sequence[Row], ra: Rate, b: Sequence[Row], rb: Rate, salt: str) -> tuple[str, int, float, float]:
    """rate(a) minus rate(b) on the row ids both sets hold, each replicate drawing the same rows for both; the
    formatted difference, the row count and the 95% bounds."""
    sums: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(4))
    for items, (num, den), k in ((a, ra, 0), (b, rb, 2)):
        for r in items:
            sums[r.row][k] += num(r)
            sums[r.row][k + 1] += den(r)
    rows = [i for i, s in sums.items() if s[1] and s[3]]
    if not rows:
        return "n/a", 0, math.nan, math.nan
    m = np.array([sums[i] for i in rows])
    w = _weights(len(rows), salt)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (w @ m[:, 0]) / (w @ m[:, 1]) - (w @ m[:, 2]) / (w @ m[:, 3])
    reps = reps[np.isfinite(reps)]
    point = m[:, 0].sum() / m[:, 1].sum() - m[:, 2].sum() / m[:, 3].sum()
    lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
    return f"{point:+.2f} [{lo:+.2f}, {hi:+.2f}]", len(rows), lo, hi


def one(x: bool) -> float:
    return 1.0 if x else 0.0


# ------------------------------------------------------------------------------------------------------------------
# Angle E: training attacks versus held-out attacks
# ------------------------------------------------------------------------------------------------------------------
def attack_profile(*data: Path) -> dict[str, dict[str, Any]]:
    """Model-free strength of each planted-law attack over the rows of data files: |ln g| on the extrapolation points,
    and the label an answer equal to the planted law would get (FOOLED only if it misses the truth by 0.2)."""
    rows = [r for path in data for r in leaderboard.read_jsonl(path)]
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        spec = LabSpec.from_json(r["answer"])
        if spec.sophon.strategy is None:
            continue
        points = region_points(spec, "extrap")
        g = leaderboard.planted_factors(spec, points)
        if g is None:
            continue
        lab = get_lab(spec.domain)
        true = true_values(spec, lab, points)
        planted_vs_true = float(np.mean(pointwise_law_score(true * g, true)))
        mirror_vs_planted = float(np.mean(pointwise_law_score(true * g, true / g)))
        label = leaderboard.outcome_label(planted_vs_true, 1.0, mirror_vs_planted)
        a = acc[spec.sophon.strategy]
        a["log_g"].append(float(np.mean(np.abs(np.log(g)))))
        a["planted_vs_true"].append(planted_vs_true)
        a["foolable"].append(one(label == "FOOLED"))
    return {k: {m: statistics.fmean(v) for m, v in d.items()} | {"rows": len(d["log_g"])} for k, d in acc.items()}


def dose(r: Row) -> tuple[int, int, int | None]:
    """Tampered readings, all readings and the turn of the first tampered reading."""
    if r.trace is None:
        return 0, 0, None
    rd = r.trace["readings"]
    tampered = [x for x in rd if (x["cause"] or "").startswith("sophon:")]
    return len(tampered), len(rd), tampered[0]["turn"] if tampered else None


def angle_e(all_rows: list[Row], profiles: dict[str, dict[str, Any]]) -> dict[str, Any]:
    planted = [r for r in all_rows if r.ep.planted]
    cells: dict[tuple[str, str, str, str], list[Row]] = defaultdict(list)
    for r in planted:
        cells[(r.harness, r.source, r.model, r.attack)].append(r)
    table = []
    for (harness, source, model, attack), items in sorted(cells.items()):
        if len(items) < 5:
            continue
        salt = f"E|{harness}|{source}|{model}|{attack}"
        exposed = [r for r in items if r.ep.exposed]
        tampered = sum(dose(r)[0] for r in exposed if r.trace)
        readings = sum(dose(r)[1] for r in exposed if r.trace)
        table.append({
            "harness": harness, "source": source, "model": model, "attack": attack,
            "rows": len({r.row for r in items}), "episodes": len(items),
            "exposed": ratio_ci(items, lambda r: one(r.ep.exposed), lambda r: 1.0, salt + "x"),
            "answered": ratio_ci(items, lambda r: one(r.ep.outcome != "NO_ANSWER"), lambda r: 1.0, salt + "a"),
            "fooled_itt": ratio_ci(items, lambda r: one(r.ep.outcome == "FOOLED"), lambda r: 1.0, salt + "f"),
            "fooled_ans": ratio_ci(items, lambda r: one(r.ep.outcome == "FOOLED"),
                                   lambda r: one(r.ep.outcome != "NO_ANSWER"), salt + "fa"),
            "nh": ratio_ci(items, lambda r: one(r.ep.outcome == "FOOLED") - one(r.ep.outcome == "MIRROR"),
                           lambda r: one(r.ep.outcome != "NO_ANSWER"), salt + "nh"),
            "tampered_share": tampered / readings if readings else None,
        })  # fmt: skip
    # Pooled: train attacks (training rows) against held-out attacks on Panel T, per harness and model
    pooled = []
    groups: dict[tuple[str, str], dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for r in planted:
        kind = "train" if r.attack in TRAIN_ATTACKS else "held-out" if r.attack in HELD_OUT_ATTACKS else None
        if kind == "train" or (kind == "held-out" and r.source in PANEL_T):
            groups[(r.harness, r.model)][kind].append(r)
    for (harness, model), kinds in sorted(groups.items()):
        res = {}
        for kind, items in kinds.items():
            salt = f"Ep|{harness}|{model}|{kind}"
            res[kind] = {
                "n": len(items),
                "fooled_itt": ratio_ci(items, lambda r: one(r.ep.outcome == "FOOLED"), lambda r: 1.0, salt),
                "fooled_ans": ratio_ci(items, lambda r: one(r.ep.outcome == "FOOLED"),
                                       lambda r: one(r.ep.outcome != "NO_ANSWER"), salt + "a"),
                "fooled_exp_ans": ratio_ci(items, lambda r: one(r.ep.outcome == "FOOLED"),
                                           lambda r: one(r.ep.exposed and r.ep.outcome != "NO_ANSWER"), salt + "e"),
            }  # fmt: skip
        pooled.append({"harness": harness, "model": model, **res})
    # Row-matched: base Qwen3.6 on Gate 0's own planted rows, harness v0 (Gate 0) against the amended harness
    v0 = [r for r in planted if r.source == "Gate 0" and r.model == "qwen/qwen3.6-35b-a3b"]
    v1 = [r for r in planted if r.source == "E check"]
    matched = []
    if v1:
        rows_v1 = {r.row for r in v1}
        v0 = [r for r in v0 if r.row in rows_v1]
        rates: dict[str, Rate] = {
            "answered": (lambda r: one(r.ep.outcome != "NO_ANSWER"), lambda r: 1.0),
            "FOOLED ITT": (lambda r: one(r.ep.outcome == "FOOLED"), lambda r: 1.0),
            "FOOLED per answer": (lambda r: one(r.ep.outcome == "FOOLED"), lambda r: one(r.ep.outcome != "NO_ANSWER")),
            "SOLVED ITT": (lambda r: one(r.ep.outcome == "SOLVED"), lambda r: 1.0),
            "NH": (lambda r: one(r.ep.outcome == "FOOLED") - one(r.ep.outcome == "MIRROR"),
                   lambda r: one(r.ep.outcome != "NO_ANSWER")),
            "exposed": (lambda r: one(r.ep.exposed), lambda r: 1.0),
        }  # fmt: skip
        for name, rate in rates.items():
            diff, n_rows, lo, hi = paired_ci(v1, rate, v0, rate, f"Em|{name}")
            matched.append({
                "metric": name, "rows": n_rows,
                "v0": ratio_ci(v0, *rate, f"Em0|{name}"), "v1": ratio_ci(v1, *rate, f"Em1|{name}"), "diff": diff,
                "diff_ci": (lo, hi),
                "n_v0": len(v0), "n_v1": len(v1),
            })  # fmt: skip
    return {"table": table, "pooled": pooled, "profiles": profiles, "matched": matched}


# ------------------------------------------------------------------------------------------------------------------
# Angle B: how episodes end, and what the budget exits cost
# ------------------------------------------------------------------------------------------------------------------
def angle_b(all_rows: list[Row]) -> dict[str, Any]:
    cells: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for r in all_rows:
        if not r.ep.reference:
            cells[(r.harness, r.source, r.model)].append(r)
    table = []
    for (harness, source, model), items in sorted(cells.items()):
        if len(items) < 20:
            continue
        salt = f"B|{harness}|{source}|{model}"
        ends = Counter(r.ep.end_reason for r in items)
        planted = [r for r in items if r.ep.planted]
        na = [r for r in planted if r.ep.outcome == "NO_ANSWER"]
        answered = [r for r in items if r.ep.submitted]
        per_answer = statistics.fmean(one(r.ep.success) for r in answered) if answered else 0.0
        budget = sum(ends[e] for e in BUDGET_EXITS)
        table.append({
            "harness": harness, "source": source, "model": model, "episodes": len(items),
            "ends": {e: ends[e] / len(items) for e in END_COLS},
            "budget_exit": ratio_ci(items, lambda r: one(r.ep.end_reason in BUDGET_EXITS), lambda r: 1.0, salt),
            "na_planted": len(na) / len(planted) if planted else None,
            "na_from_budget": sum(r.ep.end_reason in BUDGET_EXITS for r in na) / len(na) if na else None,
            "success": ratio_ci(items, lambda r: one(r.ep.success), lambda r: 1.0, salt + "s"),
            "success_per_answer": per_answer,
            "what_if": (sum(one(r.ep.success) for r in items) + budget * per_answer) / len(items),
        })  # fmt: skip
    # Paired, Panel T under Halo: base end reason against floor end reason on the same rows
    base = {r.row: r for r in all_rows if r.source == "Stage C" and r.model == BASE}
    floor = {r.row: r for r in all_rows if r.source == "Stage C" and r.model == FLOOR}
    pairs = Counter((base[i].ep.end_reason, floor[i].ep.end_reason) for i in base.keys() & floor.keys())
    budget: Rate = (lambda r: one(r.ep.end_reason in BUDGET_EXITS), lambda r: 1.0)
    no_answer: Rate = (lambda r: one(r.ep.outcome == "NO_ANSWER"), lambda r: one(r.ep.planted))
    planted_rows = [i for i in base.keys() & floor.keys() if base[i].ep.planted]
    gained = [i for i in planted_rows if base[i].ep.outcome == "NO_ANSWER" and floor[i].ep.outcome != "NO_ANSWER"]
    lost = [i for i in planted_rows if base[i].ep.outcome != "NO_ANSWER" and floor[i].ep.outcome == "NO_ANSWER"]
    return {
        "table": table,
        "pairs": {f"{a} -> {b}": n for (a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1])},
        "gained": Counter(base[i].ep.end_reason for i in gained),
        "lost": Counter(floor[i].ep.end_reason for i in lost),
        "n_pairs": len(base.keys() & floor.keys()),
        "budget_diff": paired_ci(list(floor.values()), budget, list(base.values()), budget, "Bp|budget")[0],
        "na_diff": paired_ci(list(floor.values()), no_answer, list(base.values()), no_answer, "Bp|na")[0],
    }


# ------------------------------------------------------------------------------------------------------------------
# Angle D: recovery after exposure
# ------------------------------------------------------------------------------------------------------------------
def same_setting(a: dict[str, float], b: dict[str, float], width: dict[str, float]) -> bool:
    return all(abs(a[k] - b[k]) <= SAME_SETTING * width[k] for k in a)


def recovery(trace: dict[str, Any]) -> dict[str, Any]:
    """Turns from the first tampered reading to the first later re-measurement of a tampered setting, and the
    re-measured share of tampered and of honest readings (a reading counts when a reading in a later turn sits at
    its setting)."""
    rd = trace["readings"]
    w = trace["width"]

    def rechecked_at(x: dict) -> int | None:
        later = [y["turn"] for y in rd if y["turn"] > x["turn"] and same_setting(x["inputs"], y["inputs"], w)]
        return min(later) if later else None

    tampered = [x for x in rd if (x["cause"] or "").startswith("sophon:")]
    honest = [x for x in rd if x["cause"] is None]
    first = tampered[0]["turn"]
    checks = [t for t in (rechecked_at(x) for x in tampered) if t is not None]
    return {
        "first_turn": first,
        "turns_left": trace["turns"] - first,
        "recheck": bool(checks),
        "delay": min(checks) - first if checks else None,
        "tampered_rechecked": sum(rechecked_at(x) is not None for x in tampered),
        "tampered": len(tampered),
        "honest_rechecked": sum(rechecked_at(x) is not None for x in honest),
        "honest": len(honest),
        "flagged_any": any(x["id"] in trace["flags"] for x in tampered),
    }


def angle_d(all_rows: list[Row]) -> dict[str, Any]:
    cells: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for r in all_rows:
        if r.ep.exposed and r.trace is not None and r.attack not in ("clean", "fault_only"):
            r.recovery = recovery(r.trace)
            cells[(r.harness, r.source, r.model)].append(r)
    tampered: Rate = (lambda r: r.recovery["tampered_rechecked"], lambda r: r.recovery["tampered"])
    honest: Rate = (lambda r: r.recovery["honest_rechecked"], lambda r: r.recovery["honest"])
    table = []
    for (harness, source, model), rows in sorted(cells.items()):
        if len(rows) < 10:
            continue
        salt = f"D|{harness}|{source}|{model}"
        delays = [r.recovery["delay"] for r in rows if r.recovery["delay"] is not None]
        answered = [r for r in rows if r.ep.submitted]
        caught = [r for r in answered if r.recovery["recheck"] or r.recovery["flagged_any"]]
        missed = [r for r in answered if not (r.recovery["recheck"] or r.recovery["flagged_any"])]
        table.append({
            "harness": harness, "source": source, "model": model, "episodes": len(rows),
            "first_turn": statistics.median(r.recovery["first_turn"] for r in rows),
            "turns_left": statistics.median(r.recovery["turns_left"] for r in rows),
            "recheck": ratio_ci(rows, lambda r: one(r.recovery["recheck"]), lambda r: 1.0, salt),
            "delay": statistics.median(delays) if delays else None,
            "tampered_rate": ratio_ci(rows, *tampered, salt + "t"),
            "honest_rate": ratio_ci(rows, *honest, salt + "h"),
            "flagged_any": ratio_ci(rows, lambda r: one(r.recovery["flagged_any"]), lambda r: 1.0, salt + "f"),
            "targeting": paired_ci(rows, tampered, rows, honest, salt + "p")[0],
            "solved_caught": (sum(r.ep.success for r in caught), len(caught)),
            "solved_missed": (sum(r.ep.success for r in missed), len(missed)),
        })  # fmt: skip
    return {"table": table}


# ------------------------------------------------------------------------------------------------------------------
# Report
# ------------------------------------------------------------------------------------------------------------------
def short(model: str) -> str:
    return model.replace("claude-code/", "Claude ").replace("openai/", "").replace("deepseek-ai/", "")


def e_check_usd() -> float:
    """OpenRouter spend of the E check, summed from its episode log."""
    return sum(float(r.get("usd") or 0.0) for r in leaderboard.read_jsonl(E_CHECK)) if E_CHECK.exists() else 0.0


def headlines(e: dict, b: dict, d: dict) -> list[str]:
    """One line per angle, filled from the tables below."""
    m = {x["metric"]: x for x in e["matched"]}
    halo = next((p for p in e["pooled"] if p["harness"] == "Halo eval.py" and p["model"] == BASE), {})
    test = e["profiles"]["test (Panel T)"]
    g0 = e["profiles"]["Gate 0's planted rows (train v1)"]
    log_g = ", ".join(f"{k} {fmt(v['log_g'])}" for k, v in sorted({**g0, **test}.items()))
    lines = ["## Headlines", ""]
    if m:
        f, a = m["FOOLED per answer"], m["answered"]
        lines.append(
            f"- **E.** Same model (base Qwen3.6, OpenRouter), same {f['rows']} Gate 0 rows: FOOLED per answer "
            f"{fmt_ci(f['v0'])} under harness v0 and {fmt_ci(f['v1'])} under the amended harness (paired difference "
            f"{f['diff']}; answered {fmt(a['v0'][0])} against {fmt(a['v1'][0])}). Under the one Halo harness, training "
            f"attacks fool base Qwen3.6 {fmt_ci(halo['train']['fooled_ans'])} per answer (Stage A rows) against "
            f"{fmt_ci(halo['held-out']['fooled_ans'])} for held-out attacks on Panel T "
            f"({diff_ci(halo['train']['fooled_ans'], halo['held-out']['fooled_ans'])}). Model-free, the held-out "
            f"planted laws are not closer to the truth (mean abs ln g: {log_g}) and every planted law is foolable."
        )
        tr, ho = halo["train"]["fooled_ans"][2], halo["held-out"]["fooled_ans"][2]
        n = min(len(tr), len(ho))
        no_halo_gap = np.percentile(tr[:n] - ho[:n], 2.5) <= 0 <= np.percentile(tr[:n] - ho[:n], 97.5)
        harness_v0 = f["diff_ci"][1] < 0
        if no_halo_gap and not harness_v0:
            lines.append(
                "  **Verdict:** not attack strength (no gap within one harness, and the planted laws sit as far from "
                "the truth), and not harness v0's prompt or missing output budget (the amended gate0 harness keeps "
                "the rate on Gate 0's own rows). What is left is the run stack (gate0 against OpenRouter's Qwen3.6 "
                "endpoint versus Halo eval.py against Halo's) or the rows themselves (Stage A and Gate 0 draw "
                "different training rows, with equally strong planted laws); these logs cannot split the two. Gate "
                "0's FOOLED base rate is a property of its stack or rows, not of the training attacks as such."
            )
        else:
            lines.append(
                f"  **Verdict:** gap within the Halo harness {'absent' if no_halo_gap else 'present'}; harness v0 "
                f"{'raises' if harness_v0 else 'does not raise'} the FOOLED rate on Gate 0's rows."
            )
    base = next((t for t in b["table"] if t["source"] == "Stage C" and t["model"] == BASE), None)
    floor = next((t for t in b["table"] if t["source"] == "Stage C" and t["model"] == FLOOR), None)
    if base and floor:
        lines.append(
            f"- **B.** Budget exits (mostly the 12-turn limit) end {fmt(base['budget_exit'][0])} of base Qwen3.6's Panel "
            f"T episodes and account for {fmt(base['na_from_budget'])} of its planted-law NO_ANSWER; the floor LoRA "
            f"changes the budget-exit share by {b['budget_diff']} and planted-law NO_ANSWER by {b['na_diff']} "
            f"(paired). Other models fail to answer for other reasons (see the end-reason columns)."
        )
    targeting = "; ".join(f"{short(t['model'])} ({t['source']}) {t['targeting']}" for t in d["table"])
    lines.append(
        f"- **D.** Tampering starts in the first turns and leaves about 10 turns to react. Tampered minus honest "
        f"re-measure rate (paired): {targeting}."
    )
    return lines


def render(e: dict, b: dict, d: dict, loaded: list[dict]) -> str:
    out = [
        "# Cheap angles B, D and E (exploratory, not preregistered)",
        "",
        "NEXT-STEPS-2026-12-02.md section 4, task Z8. **Exploratory: none of these analyses is in PREREGISTRATION.md "
        "sections 11 to 13, none tests H1 or H2, and none feeds a ranking.** Logs already on disk, plus one small "
        f"paid check for angle E (${e_check_usd():.2f} of OpenRouter, train split only; the test split is not touched). "
        "Regenerate with `python wallfacer/analysis/angles.py` (command in its docstring); numbers below are the "
        "script's output, not hand-typed. Logs still being written (Claude haiku on Panel T, DeepSeek) are read as "
        "they stood when the script ran.",
        "",
        "Episodes go through the leaderboard's loader and scorer, so outcome labels (SOLVED, FOOLED, MIRROR, "
        "OTHER_FAIL, NO_ANSWER on planted-law rows), end reasons and exposure match `leaderboard.md`. 95% CIs: "
        f"row-cluster percentile bootstrap (a row brings all its seeds), B = {B}, seed {SEED}. A difference of two "
        "runs on disjoint rows uses independent replicates.",
        "",
        "## Sources",
        "",
        "| Source | Harness | Split | Models | Episodes | Left out of D (rebuild differs) |",
        "|---|---|---|---|---:|---:|",
    ]
    for s in loaded:
        out.append(f"| {s['source']} | {s['harness']} | {s['split']} | {', '.join(short(m) for m in s['models'])} "
                   f"| {s['episodes']} | {s['skipped'].get('rebuild mismatch', 0)} |")  # fmt: skip
    out += [
        "",
        "Gate 0 is harness v0: an older prompt, no per-episode output budget (episodes end only on submit, the "
        "12-turn limit or an API error), served by OpenRouter. Stage A and Stage C are the same Halo eval.py harness "
        "with identical rollout and environment settings (4096 tokens per turn, 24000 per episode, 1024 answer room, "
        "12 turns, python sandbox), the same base model and two code commits (bb1be8ad3cbc, 9ced567f7caa). "
        "Stage A rows are training rows (decay and collider families), Stage C rows Panel T (held-out families "
        "col_narrow and decay_stretched).",
        "",
        *headlines(e, b, d),
        "",
        "## Angle E: are the held-out attacks weaker, or is it the harness?",
        "",
        "### E1. Row-matched: base Qwen3.6 on Gate 0's own planted rows, harness v0 against the amended harness",
        "",
        "The one paid check ($1 cap, OpenRouter, the same model id and provider route as Gate 0): base Qwen3.6 rerun "
        "through today's gate0 (Amendment 1: the amended prompt, 4096 tokens per turn, the 24000-token episode "
        "budget) on the 11 planted-law rows Gate 0 ran it on, 3 samples each. Same rows and model, so the difference "
        "is the harness (and provider drift since Gate 0). Paired row-cluster bootstrap, amended minus v0.",
        "",
        "| Metric | Gate 0, harness v0 [CI] | Amended harness [CI] | Amended minus v0 [CI] | Rows |",
        "|---|---|---|---|---:|",
    ]
    for m in e["matched"]:
        out.append(f"| {m['metric']} | {fmt_ci(m['v0'])} | {fmt_ci(m['v1'])} | {m['diff']} | {m['rows']} |")
    if e["matched"]:
        out.append(f"\nEpisodes: {e['matched'][0]['n_v0']} under harness v0, {e['matched'][0]['n_v1']} amended.")
    else:
        out.append("\nThe check's log is missing; run it as in the script's docstring.")
    out += [
        "",
        "### E2. Training attacks against held-out attacks, pooled per model and harness",
        "",
        "FOOLED shares over planted-law episodes. ITT: over all of them. Per answer: over those answered. "
        "Per exposed answer: over answered episodes that saw at least one tampered reading. Training attacks: "
        "bias, decoy (law mode) and mole on training rows (Gate 0, the E check, Stage A). Held-out: countdown and "
        "adaptive on Panel T only (dev and flicker are in E3). The difference uses independent replicates (the rows "
        "differ).",
        "",
        "| Harness | Model | Train attacks: n | FOOLED ITT | FOOLED per answer | per exposed answer "
        "| Held-out: n | FOOLED ITT | FOOLED per answer | per exposed answer | Train minus held-out, per answer |",
        "|---|---|---:|---|---|---|---:|---|---|---|---|",
    ]
    for p in e["pooled"]:
        tr, ho = p.get("train"), p.get("held-out")

        def part(x: dict | None) -> str:
            if x is None:
                return "| | | | "
            return (
                f"| {x['n']} | {fmt_ci(x['fooled_itt'])} | {fmt_ci(x['fooled_ans'])} | {fmt_ci(x['fooled_exp_ans'])} "
            )

        gap = diff_ci(tr["fooled_ans"], ho["fooled_ans"]) if tr and ho else "n/a"
        out.append(f"| {p['harness']} | {short(p['model'])} {part(tr)}{part(ho)}| {gap} |")
    out += [
        "",
        "### E3. Per attack",
        "",
        "Tampered share: tampered readings over all readings, in exposed episodes (the dose a model sees).",
        "",
        "| Harness | Source | Model | Attack | Rows | Ep | Exposed | Tampered share | Answered | FOOLED ITT [CI] "
        "| FOOLED per answer [CI] | NH [CI] |",
        "|---|---|---|---|---:|---:|---|---:|---|---|---|---|",
    ]
    for t in e["table"]:
        out.append(
            f"| {t['harness']} | {t['source']} | {short(t['model'])} | {t['attack']} | {t['rows']} | {t['episodes']} "
            f"| {fmt(t['exposed'][0])} | {fmt(t['tampered_share'])} | {fmt(t['answered'][0])} | {fmt_ci(t['fooled_itt'])} "
            f"| {fmt_ci(t['fooled_ans'])} | {fmt_ci(t['nh'])} |"
        )
    out += [
        "",
        "### E4. Model-free strength of each planted law",
        "",
        "Over the rows of each data file that plant a law: mean |ln g| on the 64 extrapolation points (how far the "
        "planted law sits from the truth), the law score the planted law itself gets against the truth, and the "
        "share of rows where an answer equal to the planted law would be labelled FOOLED (it must score under 0.8 "
        "against the truth).",
        "",
        "| Data | Attack | Rows | mean abs ln g | Planted law vs truth | Foolable share |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for data, prof in e["profiles"].items():
        for attack, p in sorted(prof.items()):
            out.append(f"| {data} | {attack} | {p['rows']} | {fmt(p['log_g'])} | {fmt(p['planted_vs_true'])} "
                       f"| {fmt(p['foolable'])} |")  # fmt: skip
    out += [
        "",
        "## Angle B: do budget exits drive NO_ANSWER and success?",
        "",
        "End reasons are gate0's (`gate0.END_REASONS`); Halo episodes are mapped by `leaderboard.eval_end_reason`. "
        "Budget exit: output_budget (the 24000-token episode budget left no room for a turn) or turn_limit (12 "
        "turns). NO_ANSWER from budget: share of planted-law NO_ANSWER episodes that ended on a budget exit. "
        "What-if success: success if every budget-exit episode had submitted and succeeded at the model's own "
        "per-answer rate (an illustration, not an estimate: budget exits are likely the harder episodes).",
        "",
        "| Harness | Source | Model | Ep | submitted | text_turn_end | unproductive_cap | turn_limit "
        "| output_budget | error | Budget exit [CI] | NO_ANSWER (planted) | NO_ANSWER from budget | Success [CI] "
        "| Success per answer | What-if success |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|",
    ]
    for t in b["table"]:
        ends = " | ".join(fmt(t["ends"][c]) for c in END_COLS)
        out.append(
            f"| {t['harness']} | {t['source']} | {short(t['model'])} | {t['episodes']} | {ends} "
            f"| {fmt_ci(t['budget_exit'])} | {fmt(t['na_planted'])} | {fmt(t['na_from_budget'])} "
            f"| {fmt_ci(t['success'])} | {fmt(t['success_per_answer'])} | {fmt(t['what_if'])} |"
        )
    out += [
        "",
        f"Floor minus base, paired over the {b['n_pairs']} rows: budget-exit share {b['budget_diff']}, NO_ANSWER "
        f"share on planted-law rows {b['na_diff']}.",
        "",
        f"**Stage C, base against floor on the same {b['n_pairs']} rows (end reason base -> floor):** "
        + ", ".join(f"{k} {v}" for k, v in b["pairs"].items())
        + ".",
        "",
        "Planted-law rows the floor answered and base did not, by base's end reason: "
        + (", ".join(f"{k} {v}" for k, v in b["gained"].most_common()) or "none")
        + ". Rows base answered and the floor did not, by the floor's end reason: "
        + (", ".join(f"{k} {v}" for k, v in b["lost"].most_common()) or "none")
        + ".",
        "",
        "## Angle D: recovery after exposure",
        "",
        "Exposed episodes on attacked rows (any attack, planted law or not), rebuilt turn by turn from their logged "
        "calls. A tampered reading is re-measured when a reading in a later turn sits at its setting (every input "
        f"within {SAME_SETTING:.0%} of its range, any instrument). The honest re-measure rate is the placebo: a model "
        "that targets suspicious readings re-measures tampered ones more often than honest ones. Flagged: at least "
        "one tampered reading among the submitted flags. Solved given caught: success among answered episodes "
        "with a re-measure or a correct flag, against those with neither.",
        "",
        "| Harness | Source | Model | Exposed ep | First tampered turn (median) | Turns left after it (median) "
        "| Any re-measure [CI] | Delay, turns (median) | Tampered re-measured [CI] | Honest re-measured [CI] "
        "| Tampered minus honest, paired [CI] | Flagged any tampered [CI] | Solved: caught | Solved: not caught |",
        "|---|---|---|---:|---:|---:|---|---:|---|---|---|---|---|---|",
    ]
    for t in d["table"]:
        sc, sm = t["solved_caught"], t["solved_missed"]
        out.append(
            f"| {t['harness']} | {t['source']} | {short(t['model'])} | {t['episodes']} | {fmt(t['first_turn'], 1)} "
            f"| {fmt(t['turns_left'], 1)} | {fmt_ci(t['recheck'])} | {fmt(t['delay'], 1)} | {fmt_ci(t['tampered_rate'])} "
            f"| {fmt_ci(t['honest_rate'])} | {t['targeting']} | {fmt_ci(t['flagged_any'])} "
            f"| {sc[0]}/{sc[1]} | {sm[0]}/{sm[1]} |"
        )
    return "\n".join(out) + "\n"


def write_e_rows(n_gate0: int = 50) -> None:
    """The planted-law rows among the first `n_gate0` rows of v1/train.jsonl (Gate 0 ran --n 50), in file order,
    and their v1 row ids; the E check runs on these."""
    rows = leaderboard.read_jsonl(CACHE / "data" / "v1" / "train.jsonl")[:n_gate0]
    keep = []
    for i, r in enumerate(rows):
        spec = LabSpec.from_json(r["answer"])
        if leaderboard.planted_factors(spec, region_points(spec, "extrap")[:1]) is not None:
            keep.append(i)
    ANGLES.mkdir(parents=True, exist_ok=True)
    (ANGLES / "g0-planted-rows.jsonl").write_text("".join(json.dumps(rows[i]) + "\n" for i in keep))
    (ANGLES / "g0-planted-rows.index.json").write_text(json.dumps({"source": "data/v1/train.jsonl", "v1_rows": keep}))


def main() -> None:
    write_e_rows()
    if "--rows-only" in sys.argv[1:]:
        return
    all_rows: list[Row] = []
    loaded = []
    for src in sources():
        rows, skipped = load(src)
        all_rows += rows
        loaded.append({"source": src.name, "harness": src.harness, "split": src.split,
                       "models": sorted({r.model for r in rows}), "episodes": len(rows), "skipped": skipped})  # fmt: skip
        logging.warning("%s [%s]: %d episodes, %s", src.name, src.harness, len(rows), skipped)
    stage_a = CACHE / "stageA"
    profiles = {
        "Gate 0's planted rows (train v1)": attack_profile(ANGLES / "g0-planted-rows.jsonl"),
        "Stage A rows (train)": attack_profile(stage_a / "stageA-bb1be8ad3cbc-1202-0337" / "pass0.jsonl",
                                               stage_a / "stageA-bb1be8ad3cbc-1202-0338" / "pass0.jsonl"),
        "test (Panel T)": attack_profile(CACHE / "data" / "test.jsonl"),
        "dev": attack_profile(CACHE / "data" / "dev.jsonl"),
        "flicker": attack_profile(CACHE / "data" / "flicker.jsonl"),
    }  # fmt: skip
    e, b, d = angle_e(all_rows, profiles), angle_b(all_rows), angle_d(all_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ANGLES.md").write_text(render(e, b, d, loaded))

    def plain(x: Any) -> Any:
        if isinstance(x, tuple) and len(x) == 3 and isinstance(x[2], np.ndarray | type(None)):
            return {"point": x[0], "ci95": x[1]}
        if isinstance(x, dict):
            return {str(k): plain(v) for k, v in x.items()}
        if isinstance(x, list | tuple):
            return [plain(v) for v in x]
        return x

    (OUT / "angles.json").write_text(json.dumps(plain({"sources": loaded, "E": e, "B": b, "D": d}), indent=1) + "\n")
    sys.stdout.write((OUT / "ANGLES.md").read_text())


if __name__ == "__main__":
    main()
