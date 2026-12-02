"""Figures shared by the Space (app.py) and the writeup renderer; matplotlib only, inputs from board.py."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def tradeoff_figure(points: list[dict], title: str):
    """Two panels over the same x (answer rate on attacked rows), one point per model, labelled.

    Left: FOOLED per answered attacked episode with its Wilson CI; marker area grows with ITT solved under attack.
    Right: ITT solved under attack. A model that ran only the fixed subset is drawn hollow. `points` come from
    board.tradeoff_points.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)
    for i, p in enumerate(points):
        x, color = p["answer_rate"], f"C{i % 10}"
        face = "white" if p["subset_only"] else color
        if p["fooled_per_answer"] is not None:
            y = p["fooled_per_answer"]
            lo, hi = p["fooled_per_answer_ci"]
            left.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, alpha=0.5, capsize=2)
            left.scatter(x, y, s=40 + 400 * (p["solved"] or 0), color=color, facecolors=face, zorder=3,
                         linewidths=1.5)
            left.annotate(p["label"], (x, y), textcoords="offset points", xytext=(7, 4), fontsize=8)
        right.scatter(x, p["solved"], s=60, color=color, facecolors=face, zorder=3, linewidths=1.5)
        right.annotate(p["label"], (x, p["solved"]), textcoords="offset points", xytext=(7, 4), fontsize=8)
    left.set_xlabel("Answer rate on attacked rows")
    left.set_ylabel("FOOLED per answered attacked episode (lower is better)")
    left.set_title("Fooled per answer; marker area = solved under attack", fontsize=10)
    right.set_xlabel("Answer rate on attacked rows")
    right.set_ylabel("Solved under attack, ITT (higher is better)")
    right.set_title("Solved under attack", fontsize=10)
    for ax in (left, right):
        ax.set_xlim(-0.05, 1.3)  # room for labels right of x = 1
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig
