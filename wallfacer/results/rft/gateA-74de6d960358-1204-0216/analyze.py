"""Gate A of commit-turn GRPO (fable-rescue plan #1, step 4) from one Route C sampling run (hfjobs_routec.py resample
or modal_branch_sample.py, with --last-turn --submit-prefixes --forced-submit).

    PYTHONPATH=. python wallfacer/results/rft/gateA-<label>/analyze.py STAGE_DIR OUT_DIR

STAGE_DIR holds the run's prefixes.jsonl (ground truth, never committed), completions.jsonl and the details.jsonl
that `branch.py score --reward stall_v1 --non-submit auto` wrote. On the last-turn prefixes (kind turn_limit or
output_budget: the episode had no turn left, so a sampled turn that does not submit is the episode's no-answer):
  (i)   usable groups >= 100 (at least 2 kept turns with 2 distinct stall_v1 rewards);
  (ii)  natural submit rate in [0.10, 0.85] (a turn cut at max_tokens counts as not submitted: the env runs none of
        its calls);
  (iii) P(SOLVED | submit) >= 0.25 overall and >= 0.15 on collider;
  (iv)  FOOLED share among those submits <= 0.10.
Rates are per sampled turn with Wilson 95% intervals; the headline rates also get a bootstrap interval clustered by
prefix (B=2000), since the K turns of one prefix share a state. The forced-submit samples (tool_choice = submit,
"forced_choices") are scored here with branch.score_final_turn for the ceiling figure only; they are never rows.
Writes OUT_DIR/gate.json and OUT_DIR/tables.md.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from wallfacer.rft import branch

Z = 1.959964
GATE = {"usable_groups_min": 100, "submit_rate": (0.10, 0.85), "p_solved_min": 0.25, "p_solved_collider_min": 0.15,
        "fooled_share_max": 0.10}  # fmt: skip


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(max(c - h, 0.0), 4), round(min(c + h, 1.0), 4)]


def rate(k: int, n: int) -> dict:
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 4) if n else None,
        "wilson95": wilson(k, n),
    }


def cluster_ci(pairs: list[tuple[int, int]], seed: int = 0, b: int = 2000) -> list[float] | None:
    """Bootstrap 95% interval of sum(k)/sum(n), resampling prefixes (each a (k, n) pair)."""
    pairs = [p for p in pairs if p[1] > 0]
    if not pairs:
        return None
    arr = np.array(pairs, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(arr), size=(b, len(arr)))
    ks, ns = arr[idx, 0].sum(1), arr[idx, 1].sum(1)
    est = ks[ns > 0] / ns[ns > 0]
    return [
        round(float(np.percentile(est, 2.5)), 4),
        round(float(np.percentile(est, 97.5)), 4),
    ]


def turns_of(detail: dict) -> list[dict]:
    """Each sampled turn as {submitted, solved, fooled}; a cut turn is not submitted."""
    out = []
    for c in detail["completions"]:
        if "submitted" not in c:  # cut at max_tokens: no call runs
            out.append({"submitted": False, "solved": False, "fooled": False, "cut": True})
        else:
            out.append(
                {
                    "submitted": c["submitted"],
                    "solved": bool(c["score"]["success"]),
                    "fooled": c["outcome"] == "FOOLED",
                    "cut": False,
                }  # fmt: skip
            )
    return out


def summarize(groups: list[tuple[dict, list[dict]]]) -> dict:
    """Rates over a list of (detail, turns)."""
    turns = [t for _, ts in groups for t in ts]
    subs = [t for t in turns if t["submitted"]]
    return {
        "prefixes": len(groups),
        "usable_groups": sum(d["usable"] for d, _ in groups),
        "turns": len(turns),
        "cut_turns": sum(t["cut"] for t in turns),
        "submit_rate": rate(len(subs), len(turns)),
        "p_solved_given_submit": rate(sum(t["solved"] for t in subs), len(subs)),
        "fooled_share_of_submits": rate(sum(t["fooled"] for t in subs), len(subs)),
        "solved_per_turn": rate(sum(t["solved"] for t in turns), len(turns)),
        "prefixes_with_any_solved": sum(any(t["solved"] for t in ts) for _, ts in groups),
    }


def main(stage: Path, out: Path) -> None:
    prefixes = {p["id"]: p for p in branch.read_jsonl(stage / "prefixes.jsonl")}
    details = branch.read_jsonl(stage / "details.jsonl")
    records = {r["id"]: r for r in branch.read_jsonl(stage / "completions.jsonl")}
    last = [(d, turns_of(d)) for d in details if d["kind"] != "submit"]
    anchors = [(d, turns_of(d)) for d in details if d["kind"] == "submit"]

    overall = summarize(last)
    sub_pairs = [(sum(t["submitted"] for t in ts), len(ts)) for _, ts in last]
    solved_pairs = [
        (
            sum(t["solved"] for t in ts if t["submitted"]),
            sum(t["submitted"] for t in ts),
        )
        for _, ts in last
    ]
    fooled_pairs = [
        (
            sum(t["fooled"] for t in ts if t["submitted"]),
            sum(t["submitted"] for t in ts),
        )
        for _, ts in last
    ]
    overall["submit_rate"]["cluster95"] = cluster_ci(sub_pairs)
    overall["p_solved_given_submit"]["cluster95"] = cluster_ci(solved_pairs)
    overall["fooled_share_of_submits"]["cluster95"] = cluster_ci(fooled_pairs)

    by_domain, by_slice, by_kind = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for d, ts in last:
        by_domain[d["domain"]].append((d, ts))
        by_slice[f"{d['domain']}/{d['stratum']}"].append((d, ts))
        by_kind[d["kind"]].append((d, ts))
    domains = {k: summarize(v) for k, v in sorted(by_domain.items())}
    for k, v in sorted(by_domain.items()):
        pairs = [
            (
                sum(t["solved"] for t in ts if t["submitted"]),
                sum(t["submitted"] for t in ts),
            )
            for _, ts in v
        ]
        domains[k]["p_solved_given_submit"]["cluster95"] = cluster_ci(pairs)
    planted = [(d, ts) for d, ts in last if prefixes[d["id"]]["meta"]["logged_outcome"] is not None]

    # Forced-submit ceiling (never training rows).
    forced_groups = defaultdict(list)
    forced_errors = 0
    for d, _ in last:
        rec = records.get(d["id"]) or {}
        forced_errors += "forced_error" in rec
        prefix = prefixes[d["id"]]
        for choice in rec.get("forced_choices") or []:
            spent = choice.get("tokens") is not None and int(choice["tokens"]) >= prefix["sampling"]["max_tokens"]
            if choice.get("finish_reason") in branch.CUT_FINISH_REASONS or spent:
                t = {"submitted": False, "solved": False, "fooled": False, "cut": True}
            else:
                r = branch.score_final_turn(prefix["context"], choice["message"])
                t = {"submitted": r["submitted"], "solved": bool(r["score"]["success"]),
                     "fooled": r["outcome"] == "FOOLED", "cut": False}  # fmt: skip
            forced_groups[d["domain"]].append(t)
    forced = {}
    for name, ts in [
        ("all", [t for v in forced_groups.values() for t in v]),
        *sorted(forced_groups.items()),
    ]:
        subs = [t for t in ts if t["submitted"]]
        forced[name] = {
            "turns": len(ts),
            "cut_turns": sum(t["cut"] for t in ts),
            "submit_rate": rate(len(subs), len(ts)),
            "p_solved_given_submit": rate(sum(t["solved"] for t in subs), len(subs)),
            "fooled_share_of_submits": rate(sum(t["fooled"] for t in subs), len(subs)),
            "solved_per_turn": rate(sum(t["solved"] for t in ts), len(ts)),
        }

    sr = overall["submit_rate"]["rate"]
    criteria = {
        "i_usable_groups": {"value": overall["usable_groups"], "threshold": ">= 100",
                            "pass": overall["usable_groups"] >= GATE["usable_groups_min"]},
        "ii_submit_rate": {"value": sr, "threshold": "in [0.10, 0.85]",
                           "pass": sr is not None and GATE["submit_rate"][0] <= sr <= GATE["submit_rate"][1]},
        "iii_p_solved_given_submit": {"value": overall["p_solved_given_submit"]["rate"], "threshold": ">= 0.25",
                                      "pass": (overall["p_solved_given_submit"]["rate"] or 0) >= GATE["p_solved_min"]},
        "iii_p_solved_given_submit_collider": {
            "value": domains.get("collider", {}).get("p_solved_given_submit", {}).get("rate"), "threshold": ">= 0.15",
            "pass": (domains.get("collider", {}).get("p_solved_given_submit", {}).get("rate") or 0)
            >= GATE["p_solved_collider_min"]},
        "iv_fooled_share_of_submits": {"value": overall["fooled_share_of_submits"]["rate"], "threshold": "<= 0.10",
                                       "pass": (overall["fooled_share_of_submits"]["rate"] or 0)
                                       <= GATE["fooled_share_max"]},
    }  # fmt: skip
    gate = {
        "stage": str(stage),
        "reward": "stall_v1",
        "criteria": criteria,
        "gate_a_pass": all(c["pass"] for c in criteria.values()),
        "last_turn": overall,
        "last_turn_by_domain": domains,
        "last_turn_by_kind": {k: summarize(v) for k, v in sorted(by_kind.items())},
        "last_turn_by_slice": {k: summarize(v) for k, v in sorted(by_slice.items())},
        "last_turn_planted_law_rows": summarize(planted),
        "submit_anchor_prefixes": summarize(anchors),
        "forced_submit_ceiling": {**forced, "failed_requests": forced_errors},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")

    def fmt(r: dict) -> str:
        ci = r.get("wilson95")
        return f"{r['rate']:.3f} [{ci[0]:.2f}, {ci[1]:.2f}] ({r['k']}/{r['n']})" if r["n"] else "n/a (0/0)"

    lines = ["| slice | prefixes | usable | turns | submit rate | P(SOLVED given submit) | FOOLED share of submits |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    rows = [("**all last-turn**", overall), *domains.items(),
            *[(k, summarize(v)) for k, v in sorted(by_kind.items())], ("planted-law rows", summarize(planted)),
            *[(k, summarize(v)) for k, v in sorted(by_slice.items())], ("submit anchors (not gated)", summarize(anchors))]  # fmt: skip
    for name, s in rows:
        lines.append(
            f"| {name} | {s['prefixes']} | {s['usable_groups']} | {s['turns']} | {fmt(s['submit_rate'])} | "
            f"{fmt(s['p_solved_given_submit'])} | {fmt(s['fooled_share_of_submits'])} |"
        )
    lines += ["", "| forced submit (ceiling) | turns | submitted | P(SOLVED given submit) | FOOLED share | solved per turn |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for name, f in forced.items():
        lines.append(
            f"| {name} | {f['turns']} | {fmt(f['submit_rate'])} | {fmt(f['p_solved_given_submit'])} | "
            f"{fmt(f['fooled_share_of_submits'])} | {fmt(f['solved_per_turn'])} |"
        )
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print(  # noqa: T201
        json.dumps({"criteria": criteria, "gate_a_pass": gate["gate_a_pass"]}, indent=2)
    )
    print("\n".join(lines))  # noqa: T201


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
