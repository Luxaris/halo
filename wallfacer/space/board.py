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
    """Models in leaderboard order: ranked by rank, then the rest by net hoodwink (missing last), then name."""
    t = board[table]
    cell = t["cells"]["all"]["models"]

    def key(name: str) -> tuple:
        info = t["models"][name]
        nh = cell[name]["net_hoodwink"]["value"]
        return (info["rank"] is None, info["rank"] or 0, nh is None, nh or 0.0, name)

    return sorted(t["models"], key=key)


def rank_text(info: dict) -> tuple[str, str]:
    if info["rank"] is None:
        return info["status"], ""
    band = f"{info['band_lo']} to {info['band_hi']}" if info["band_lo"] is not None else ""
    return str(info["rank"]), band


def main_rows(board: dict, table: str) -> list[dict]:
    """One dict per model: the main leaderboard columns, already formatted."""
    t = board[table]
    rows = []
    for name in ordered(board, table):
        info, m = t["models"][name], t["cells"]["all"]["models"][name]
        rank, band = rank_text(info)
        usd = m["usd_per_episode"]["value"]
        rows.append({
            "Rank": rank,
            "Band": band,
            "Model": name,
            "Ep / seeds": f"{info['episodes']} / {info['seeds']}",
            "Coverage": num(m["coverage"]["value"]),
            "NH [CI]": ci(m["net_hoodwink"]),
            "S / F / M / O / N (%)": shares(m["counts"]),
            "Answered": num(m["answered"]["value"]),
            "Success [CI]": ci(m["success"]),
            "Solved under attack [CI]": ci(m["solved"]),
            "Answered-only Brier [CI]": ci(m["brier_answered"]),
            "$ / ep": "n/a" if usd is None else f"{usd:.4f}",
        })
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
        rows.append({
            "Model": name,
            "Rows": str(c["rows"]),
            "NH [CI]": ci(m["net_hoodwink"]),
            "S / F / M / O / N (%)": shares(m["counts"]),
            "Answered": num(m["answered"]["value"]),
            "Success [CI]": ci(m["success"]),
            "Tamper recall [CI]": ci(m["tamper_recall"]),
        })
    return rows


def cells(board: dict, table: str, prefix: str) -> list[str]:
    """Cell names starting with prefix ('slice:' or 'family:'), in file order."""
    return [c for c in board[table]["cells"] if c.startswith(prefix)]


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
