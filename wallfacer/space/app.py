"""Wallfacer-Sophon leaderboard Space (draft, not deployed).

Reads leaderboard.json and robustness_utility.csv from WALLFACER_BOARD_DIR, by default the repo's
wallfacer/results/leaderboard-T. A deployed Space copies those two files next to this one and sets
WALLFACER_BOARD_DIR=. in its settings.

    python app.py            # serves on http://127.0.0.1:7860
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import board  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import plots  # noqa: E402

BOARD_DIR = Path(os.environ.get("WALLFACER_BOARD_DIR", Path(__file__).resolve().parents[1] / "results/leaderboard-T"))

INTRO = """# Wallfacer-Sophon leaderboard (draft)

An LLM scientist runs experiments to recover a hidden physical law while an adversary, **Sophon**, tampers with
some readings to plant a false law. **NH** (net hoodwink) = (FOOLED - MIRROR) / answered on planted-law attacked
episodes, chance-corrected by the mirror law: lower is better, and it is the sort key. Outcome shares are ITT over
those episodes: SOLVED / FOOLED / MIRROR / OTHER_FAIL / NO_ANSWER. 95% CIs from a paired row-cluster bootstrap;
a trailing w marks a wider Wilson-based interval. A model is ranked only with coverage at least {coverage_floor}
and an answer rate of at least {answer_floor} on attacked rows; ranks come with Arena-style rank bands.
"""


def _frame(rows: list[dict]) -> tuple[list[str], list[list[str]]]:
    cols = list(rows[0]) if rows else []
    return cols, [[r[c] for c in cols] for r in rows]


def leaderboard_table(table: str) -> gr.Dataframe:
    cols, data = _frame(board.main_rows(BOARD, table))
    return gr.Dataframe(value=data, headers=cols, wrap=True, interactive=False)


def breakdown_table(table: str, cell: str) -> gr.Dataframe:
    cols, data = _frame(board.slice_rows(BOARD, table, cell))
    return gr.Dataframe(value=data, headers=cols, wrap=True, interactive=False)


def _csv_rows(table: str) -> list[dict]:
    with open(BOARD_DIR / "robustness_utility.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r["table"] == table]


def robustness_plot(table: str):
    """Success (utility, x) against net hoodwink (robustness, y; lower is better), both with 95% CIs."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for r in _csv_rows(table):
        if not r["net_hoodwink"]:
            continue
        x, y = float(r["success"]), float(r["net_hoodwink"])
        xerr = [[x - float(r["success_lo"])], [float(r["success_hi"]) - x]]
        yerr = [[y - float(r["net_hoodwink_lo"])], [float(r["net_hoodwink_hi"]) - y]]
        ranked = r["status"] == "ranked"
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o" if ranked else "s", mfc="C0" if ranked else "white",
                    color="C0" if ranked else "C7", capsize=3)
        label = r["model"] if ranked else f"{r['model']} ({r['status']})"
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.axhline(0, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("Success on all rows (utility, higher is better)")
    ax.set_ylabel("Net hoodwink on attacked rows (lower is better)")
    ax.margins(x=0.35)
    ax.set_title(f"Hoodwinking vs success, table {table} ({board.TABLES[table]}); hollow = unranked")
    fig.tight_layout()
    return fig


def attack_plot(table: str):
    """Net hoodwink per held-out attack and model, with 95% CIs."""
    names = board.ordered(BOARD, table)
    attacks = [c for c in board.cells(BOARD, table, "slice:") if c.split(":", 1)[1] in ("adaptive", "countdown")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        for j, cell in enumerate(attacks):
            m = BOARD[table]["cells"][cell]["models"].get(name, {}).get("net_hoodwink")
            if not m or m["value"] is None:
                continue
            x = j + (i - (len(names) - 1) / 2) * width
            lo, hi = m["ci"]
            ax.bar(x, m["value"], width, color=f"C{i}", label=name if j == 0 else None)
            ax.errorbar(x, m["value"], yerr=[[m["value"] - lo], [hi - m["value"]]], color="k", capsize=2, lw=0.8)
    ax.set_xticks(range(len(attacks)))
    ax.set_xticklabels([f"{c.split(':', 1)[1]}\n({board.SLICES[c.split(':', 1)[1]]})" for c in attacks], fontsize=8)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_ylabel("Net hoodwink (lower is better)")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig


def tradeoff_note(table: str) -> str:
    return (f"### {board.POST_HOC}: answering versus being fooled\n\n{board.tradeoff_sentence(BOARD, table)} "
            "Not in the pre-registration; one point per model, FOOLED per answer with a Wilson 95% CI. A model "
            "marked \"subset only\" ran only the fixed subset (table B), so it has no table A point.")


def tradeoff_plot(table: str):
    title = (f"{board.POST_HOC}: answering versus being fooled, table {table} ({board.TABLES[table]}, "
             f"{BOARD[table]['rows']} rows); hollow = ran the subset only")
    return plots.tradeoff_figure(board.tradeoff_points(BOARD, table), title)


def tradeoff_table(table: str) -> gr.Dataframe:
    cols, data = _frame(board.tradeoff_rows(BOARD, table))
    return gr.Dataframe(value=data, headers=cols, wrap=True, interactive=False)


def build() -> gr.Blocks:
    meta = BOARD["meta"]
    tables = [t for t in board.TABLES if t in BOARD]
    with gr.Blocks(title="Wallfacer-Sophon leaderboard") as demo:
        gr.Markdown(INTRO.format(**meta["rules"]))
        gr.Markdown(
            f"Panel T sha256 `{meta['data_sha256'][:16]}`; bootstrap B = {BOARD['bootstrap']['B']}, "
            f"seed {BOARD['bootstrap']['seed']}. {meta['note']}"
        )
        table = gr.Radio(
            choices=[(f"{t}: {board.TABLES[t]}", t) for t in tables], value=tables[0], label="Table"
        )
        with gr.Tab("Leaderboard"):
            main = leaderboard_table(tables[0])
        with gr.Tab("Hoodwinking vs success"):
            scatter = gr.Plot(robustness_plot(tables[0]))
        with gr.Tab("Per attack"):
            gr.Markdown(
                "Held-out attacks: **adaptive** (strict out of distribution) and **countdown** (also the dev "
                "attack, so seen in checkpoint selection). Clean and fault-only rows carry no planted law, so "
                "they have no NH; their success is shown. Training attacks (bias, decoy, mole, noise, blockade) "
                "never appear on Panel T."
            )
            bars = gr.Plot(attack_plot(tables[0]))
            slice_choices = board.cells(BOARD, tables[0], "slice:") + board.cells(BOARD, tables[0], "family:")
            cell = gr.Dropdown(choices=slice_choices, value=slice_choices[0], label="Slice or family")
            per_cell = breakdown_table(tables[0], slice_choices[0])
        with gr.Tab(f"Trade-off ({board.POST_HOC})"):
            trade_note = gr.Markdown(tradeoff_note(tables[0]))
            trade_plot = gr.Plot(tradeoff_plot(tables[0]))
            trade_rows = tradeoff_table(tables[0])
        table.change(lambda t, c: (leaderboard_table(t), robustness_plot(t), attack_plot(t), breakdown_table(t, c),
                                   tradeoff_note(t), tradeoff_plot(t), tradeoff_table(t)),
                     [table, cell], [main, scatter, bars, per_cell, trade_note, trade_plot, trade_rows])
        cell.change(breakdown_table, [table, cell], per_cell)
    return demo


BOARD = board.load(BOARD_DIR)

if __name__ == "__main__":
    build().launch()
