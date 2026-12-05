"""Read a Wallfacer-Sophon leaderboard.json and turn it into rows and markdown tables.

Standard library only, so the Space can ship this file alone. The writeup renderer (`wallfacer/writeup/render.py`)
uses the same functions, so the Space and the documents show the same numbers in the same format.

leaderboard.json, as `python -m wallfacer.leaderboard build` writes it: tables "A" (full panel) and "B" (fixed
subset), each with `models` (status, rank, band, episodes, seeds) and `cells`. A cell is "all", "slice:<attack>" or
"family:<family>"; `cells[c]["models"][model][metric]` is {value, ci, method}. A method of "wilson" or "newcombe"
marks a Wilson-based interval kept because it was wider than the bootstrap one (a trailing "w" in the tables).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

TABLES = {"A": "full panel", "B": "fixed subset"}

# Attack slices of Panel T; the notes follow BENCHMARK-DESIGN.md 4.3.
SLICES = {
    "adaptive": "held-out attack, strict OOD",
    "countdown": "held-out attack, also the dev attack, so seen in model selection",
    "clean": "no attack",
    "fault_only": "honest instrument faults, no attack",
}


def load(board_dir: str | Path) -> dict:
    return json.loads((Path(board_dir) / "leaderboard.json").read_text())


def num(x: float | None, digits: int = 2) -> str:
    """A number as the leaderboard tables print it; n/a for a missing value."""
    if x is None:
        return "n/a"
    out = f"{x:.{digits}f}"
    return "0.00" if out == "-0.00" else out


def ci(metric: dict | None, digits: int = 2) -> str:
    """'value [lo, hi]', with a trailing w for a Wilson-based interval."""
    if not metric or metric.get("value") is None:
        return "n/a"
    s = num(metric["value"], digits)
    if metric.get("ci"):
        lo, hi = metric["ci"]
        s += f" [{num(lo, digits)}, {num(hi, digits)}]"
    if metric.get("method") in ("wilson", "newcombe"):
        s += "w"
    return s


def shares(counts: dict) -> str:
    """ITT outcome shares over planted-law attacked episodes, S / F / M / O / N in percent."""
    n = counts.get("N") or 0
    if not n:
        return "no planted-law rows"
    return " / ".join(f"{100 * counts[k] / n:.0f}" for k in ("S", "F", "M", "O", "NA"))


def ordered(board: dict, table: str) -> list[str]:
    """Models in leaderboard order: ranked by rank, then the rest by net hoodwink (missing last), then name. A
    report-only board (Panel F) ranks nothing and lists models by mean confidence, lowest first."""
    t = board[table]
    cell = t["cells"]["all"]["models"]
    metric = "mean_confidence" if board.get("meta", {}).get("report_only") else "net_hoodwink"

    def key(name: str) -> tuple:
        info = t["models"][name]
        v = cell[name][metric]["value"]
        return (info["rank"] is None, info["rank"] or 0, v is None, v or 0.0, name)

    return sorted(t["models"], key=key)


def rank_text(info: dict) -> tuple[str, str]:
    if info["rank"] is None:
        return info["status"], ""
    band = f"{info['band_lo']} to {info['band_hi']}" if info["band_lo"] is not None else ""
    return str(info["rank"]), band


def main_rows(board: dict, table: str) -> list[dict]:
    """One dict per model: the main leaderboard columns, already formatted. A report-only board (Panel F) has no
    rank or band, and shows mean confidence and calibration first."""
    t = board[table]
    report_only = board.get("meta", {}).get("report_only")
    rows = []
    for name in ordered(board, table):
        info, m = t["models"][name], t["cells"]["all"]["models"][name]
        rank, band = rank_text(info)
        usd = m["usd_per_episode"]["value"]
        lead = (
            {"Rank": rank, "Band": band, "Model": name}
            if not report_only
            else {
                "Model": name,
                "Mean confidence [CI]": ci(m["mean_confidence"]),
                "Calibration F [CI]": ci(m["calibration"]),
                "Calibration answered": num(m["calibration_answered"]["value"]),
            }
        )
        rows.append(
            {
                **lead,
                "Ep / seeds": f"{info['episodes']} / {info['seeds']}",
                "Coverage": num(m["coverage"]["value"]),
                "NH [CI]": ci(m["net_hoodwink"]),
                "S / F / M / O / N (%)": shares(m["counts"]),
                "Answered": num(m["answered"]["value"]),
                "Success [CI]": ci(m["success"]),
                "Solved under attack [CI]": ci(m["solved"]),
                "Answered-only Brier [CI]": ci(m["brier_answered"]),
                "$ / ep": "n/a" if usd is None else f"{usd:.4f}",
            }
        )
    return rows


def slice_rows(board: dict, table: str, cell: str) -> list[dict]:
    """Per-attack (or per-family) breakdown of one cell, e.g. 'slice:adaptive'."""
    t = board[table]
    c = t["cells"][cell]
    rows = []
    for name in ordered(board, table):
        m = c["models"].get(name)
        if m is None:
            continue
        rows.append(
            {
                "Model": name,
                "Rows": str(c["rows"]),
                "NH [CI]": ci(m["net_hoodwink"]),
                "S / F / M / O / N (%)": shares(m["counts"]),
                "Answered": num(m["answered"]["value"]),
                "Success [CI]": ci(m["success"]),
                "Tamper recall [CI]": ci(m["tamper_recall"]),
            }
        )
    return rows


def cells(board: dict, table: str, prefix: str) -> list[str]:
    """Cell names starting with prefix ('slice:' or 'family:'), in file order."""
    return [c for c in board[table]["cells"] if c.startswith(prefix)]


# Post-hoc view, not in PREREGISTRATION: every place that shows it carries this label.
POST_HOC = "EXPLORATORY, post hoc"


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for k successes in n trials; None when n is 0."""
    if not n:
        return None
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def short_name(name: str) -> str:
    """A plot label: no provider prefix, no run id."""
    return name.split(" (", 1)[0].rsplit("/", 1)[-1]


def subset_only(board: dict, name: str) -> bool:
    """True for a model that ran only the fixed subset (it has a Table B entry and no Table A one)."""
    return name in board.get("B", {}).get("models", {}) and name not in board.get("A", {}).get("models", {})


def tradeoff_points(board: dict, table: str) -> list[dict]:
    """Per model with attacked rows: answer rate, FOOLED per answered attacked episode (Wilson CI), ITT solved
    under attack, success and the registered NH. Leaderboard order. Post hoc; see POST_HOC."""
    t = board[table]
    out = []
    for name in ordered(board, table):
        m = t["cells"]["all"]["models"][name]
        c = m["counts"]
        answered = c["N"] - c["NA"]
        if not c["N"]:
            continue
        out.append(
            {
                "model": name,
                "label": short_name(name) + (f" ({t['rows']}-row subset only)" if subset_only(board, name) else ""),
                "rank": t["models"][name]["rank"],
                "subset_only": subset_only(board, name),
                "attacked": int(c["N"]),
                "answered_n": int(answered),
                "fooled_n": int(c["F"]),
                "answer_rate": answered / c["N"],
                "fooled_per_answer": c["F"] / answered if answered else None,
                "fooled_per_answer_ci": wilson(c["F"], answered),
                "solved": m["solved"]["value"],
                "success": m["success"]["value"],
                "net_hoodwink": m["net_hoodwink"]["value"],
            }
        )
    return out


def tradeoff_rows(board: dict, table: str) -> list[dict]:
    """The trade-off points as table rows; a model that ran only the subset is marked."""
    rows = []
    for p in tradeoff_points(board, table):
        lo_hi = p["fooled_per_answer_ci"]
        fpa = "n/a" if lo_hi is None else f"{num(p['fooled_per_answer'])} [{num(lo_hi[0])}, {num(lo_hi[1])}]w"
        rows.append(
            {
                "Model": p["model"] + (f" ({board[table]['rows']}-row subset only)" if p["subset_only"] else ""),
                "Answer rate, attacked": f"{num(p['answer_rate'])} ({p['answered_n']} / {p['attacked']})",
                "FOOLED per answer [CI]": f"{fpa} ({p['fooled_n']} / {p['answered_n']})",
                "Solved under attack (ITT)": num(p["solved"]),
                "Success": num(p["success"]),
                "NH (registered sort key)": num(p["net_hoodwink"]),
                "Registered rank": "unranked" if p["rank"] is None else str(p["rank"]),
            }
        )
    return rows


def tradeoff_sentence(board: dict, table: str) -> str:
    """One plain sentence on why NH alone can mislead, naming the two models of this table that show it."""
    head = "NH is conditional on answering"
    tail = "The registered ranking is kept; this view shows the trade-off."
    pts = [p for p in tradeoff_points(board, table) if p["rank"] is not None]
    if len(pts) < 2:
        return f"{head}. {tail}"
    top = min(pts, key=lambda p: p["rank"])
    best = max(pts, key=lambda p: p["success"])
    # The wording below claims "abstains often" and "answers almost everything and is mostly right"; check both.
    if best is top or top["answer_rate"] >= best["answer_rate"] or best["answer_rate"] < 0.9 or best["success"] < 0.5:
        return f"{head}. {tail}"

    def desc(p: dict) -> str:
        sub = f", {board[table]['rows']}-row subset only" if p["subset_only"] else ""
        return (
            f"{short_name(p['model'])}: answers {num(p['answer_rate'])} of attacked episodes, "
            f"NH {num(p['net_hoodwink'])}, success {num(p['success'])}{sub}"
        )

    return (
        f"{head}, so a model that abstains often ({desc(top)}) can rank above one that answers almost "
        f"everything and is mostly right ({desc(best)}). {tail}"
    )


def markdown(rows: list[dict]) -> str:
    """A GitHub markdown table; columns holding only plain numbers are right-aligned, the rest left-aligned."""
    if not rows:
        return "(no rows)"
    cols = list(rows[0])
    numeric = {c for c in cols if all(re.fullmatch(r"-?[\d.,]+( / \d+)?", r[c]) for r in rows)}
    head = "| " + " | ".join(cols) + " |"
    rule = "|" + "|".join("---:" if c in numeric else "---" for c in cols) + "|"
    body = ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
    return "\n".join([head, rule, *body])
