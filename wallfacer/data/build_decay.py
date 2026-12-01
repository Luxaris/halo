"""Offline build of the real nuclear-data table used by wallfacer.labs.decay.

Tool: radioactivedecay 0.6.1 (dataset icrp107_ame2020_nubase2020: ICRP Publication 107 decay data with
AME2020/NUBASE2020 masses). https://github.com/radioactivedecay/radioactivedecay
Command (run from the repo root; installs nothing system-wide):
    uv run --no-project --with radioactivedecay==0.6.1 python wallfacer/data/build_decay.py

Output: wallfacer/data/decay_nuclides.json with
- nuclides: every nuclide whose half-life lies in the counting window, with its half-life in seconds.
- chains: real linear decay series from a pure parent, grouped by family category:
    single  one counted member, every progeny stable or negligible over the episode
    chain   2-3 counted members linked with branching fraction >= 0.95
    branch  2 counted members where the parent feeds the daughter in a fraction 0.05..0.95 of decays
  Members shorter than SHORT_EQ_S that sit in equilibrium with their parent are folded into the parent (they only
  change the counter's effective efficiency), and progeny much longer-lived than every member are treated as stable.
- reference: activities computed by radioactivedecay itself for a few chains, so tests can check the runtime
  closed-form Bateman law against the published solver.

Runtime code never imports radioactivedecay; it only reads this JSON.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import radioactivedecay as rd

OUT = Path(__file__).with_name("decay_nuclides.json")
MIN_T_S = 600.0  # 10 min: a 60 s count then sees the rate change by under 7%
MAX_T_S = 100 * 365.25 * 86400.0
SHORT_EQ_S = 600.0  # members shorter than this and much shorter than the parent are in equilibrium
EQ_RATIO = 1e-3
NEGLIGIBLE_RATIO = 1e5  # progeny this much longer-lived than its parent contributes no visible activity
MAX_SPREAD = 60.0  # longest / shortest counted half-life in one chain


def half_life(name: str) -> float:
    return float(rd.Nuclide(name).half_life("s"))


def counted_children(name: str) -> list[tuple[str, float]] | None:
    """Radioactive progeny that matter for counting, with fractions. None if the series is unusable here."""
    t_parent = half_life(name)
    out: list[tuple[str, float]] = []
    stack = [(name, 1.0, t_parent)]
    while stack:
        cur, frac, t_cur = stack.pop()
        nuc = rd.Nuclide(cur)
        for child, f in zip(nuc.progeny(), nuc.branching_fractions(), strict=True):
            if f <= 0:
                continue
            if child == "SF":
                if f > 1e-3:
                    return None  # fission products would add a spread of unknown activities
                continue
            t_child = half_life(child)
            if math.isinf(t_child) or t_child > NEGLIGIBLE_RATIO * t_parent:
                continue
            if t_child < SHORT_EQ_S and t_child < EQ_RATIO * t_cur:
                stack.append((child, frac * f, t_cur))  # folded into the member above it
                continue
            if not MIN_T_S <= t_child <= MAX_T_S:
                return None
            out.append((child, frac * f))
    return out


def linear_series(parent: str) -> tuple[list[str], list[float]] | None:
    members, fractions = [parent], []
    while True:
        kids = counted_children(members[-1])
        if kids is None or len(kids) > 1:
            return None
        if not kids:
            return members, fractions
        child, f = kids[0]
        if child in members or len(members) == 3:
            return None
        members.append(child)
        fractions.append(round(f, 6))


def main() -> None:
    nuclides = {}
    for name in rd.DEFAULTDATA.nuclides:
        t = half_life(name)
        if MIN_T_S <= t <= MAX_T_S:
            nuclides[name] = t
    chains: dict[str, list[dict]] = {"single": [], "chain": [], "branch": []}
    for parent in sorted(nuclides):
        series = linear_series(parent)
        if series is None:
            continue
        members, fractions = series
        ts = [nuclides[m] for m in members]
        if max(ts) / min(ts) > MAX_SPREAD or len(set(ts)) != len(ts):
            continue
        entry = {"members": members, "half_lives_s": ts, "fractions": fractions}
        if len(members) == 1:
            chains["single"].append(entry)
        elif all(f >= 0.95 for f in fractions):
            chains["chain"].append(entry)
        elif len(members) == 2 and 0.05 <= fractions[0] <= 0.95:
            chains["branch"].append(entry)
    reference = []
    for cat in ("chain", "branch"):
        for entry in chains[cat][:4]:
            t_max = 3 * max(entry["half_lives_s"])
            times = [t_max * k / 8 for k in range(9)]
            acts = {m: [] for m in entry["members"]}
            inv = rd.Inventory({entry["members"][0]: 1.0}, "Bq")
            for t in times:
                a = inv.decay(t, "s").activities("Bq")
                for m in entry["members"]:
                    acts[m].append(float(a.get(m, 0.0)))
            reference.append({**entry, "times_s": times, "activity_bq": acts})
    table = {
        "meta": {
            "tool": "radioactivedecay",
            "version": rd.__version__,
            "dataset": rd.DEFAULTDATA.dataset_name,
            "command": "uv run --no-project --with radioactivedecay==0.6.1 python wallfacer/data/build_decay.py",
            "min_half_life_s": MIN_T_S,
            "max_half_life_s": MAX_T_S,
        },
        "nuclides": nuclides,
        "chains": chains,
        "reference": reference,
    }
    OUT.write_text(json.dumps(table, indent=0, sort_keys=True))
    print(f"wrote {OUT}: {len(nuclides)} nuclides, " + ", ".join(f"{k}={len(v)}" for k, v in chains.items()))  # noqa: T201


if __name__ == "__main__":
    main()
