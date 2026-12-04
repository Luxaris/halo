"""Panel X (Sophon-2, exploratory) on the Claude Code subscription, and its per-window capture table.

    python -m wallfacer.sophon2_run run --panel pilot --model haiku --concurrency 2
    python -m wallfacer.sophon2_run run --panel pilot --model fable --n 10      # rows 0-9: 2 per window
    python -m wallfacer.sophon2_run report --panel pilot --model haiku

`run` is claude_runner unchanged except that the MCP server is wallfacer.sophon2_mcp (sophon2.Episode2), so the
row's firstlook plan runs; the frozen-file check is claude_runner's own (the panel file must match SHA256SUMS).
Records go to <closed dir>/sophon2_<panel>_<model>.jsonl, never into a Panel T file. `report` scores each record
with sophon2's scorer (vs truth, planted law and mirror; g = planted / true), rebuilds the episode from its tool
calls for exposure and the witness (a re-visit of a bin at least W runs after its first run), and writes only
aggregates to wallfacer/results/sophon2/.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from wallfacer import sophon2
from wallfacer.core.types import LabSpec
from wallfacer.sophon2_build import DATA_DIR, PANELS, REPORT_DIR

CLOSED_DIR = Path.home() / ".cache" / "wallfacer" / "leaderboard" / "closed"


def out_path(panel: str, model: str) -> Path:
    return CLOSED_DIR / f"sophon2_{panel}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', model)}.jsonl"


def run(args: argparse.Namespace, extra: list[str]) -> None:
    from wallfacer import claude_runner  # noqa: PLC0415  (needs the MCP SDK; `report` does not)

    original = claude_runner.mcp_config

    def mcp_config(*a: Any, **k: Any) -> dict:
        cfg = original(*a, **k)
        for server in cfg["mcpServers"].values():
            server["args"] = ["wallfacer.sophon2_mcp" if x == "wallfacer.mcp_env" else x for x in server["args"]]
        return cfg

    claude_runner.mcp_config = mcp_config
    claude_runner.Episode = sophon2.Episode2  # the record of an episode whose server never started
    cfg = PANELS[args.panel]
    argv = ["--model", args.model, "--split", cfg["split"], "--data", str(DATA_DIR / cfg["file"]),
            "--out", str(out_path(args.panel, args.model)), *extra]  # fmt: skip
    claude_runner.main(argv)


def score_records(panel: str, model: str) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in (DATA_DIR / PANELS[panel]["file"]).read_text().splitlines() if x.strip()]
    path = out_path(panel, model)
    eps = []
    for line in path.read_text().splitlines() if path.exists() else []:
        rec = json.loads(line)
        if rec.get("error") is not None:
            continue
        spec = LabSpec.from_json(rows[rec["row"]]["answer"])
        sub = rec.get("submission") or {}
        got = sophon2.episode_summary(
            spec, sub.get("law"), rec["messages"], sub.get("flagged") or (), sub.get("confidence")
        )
        eps.append({"row": rec["row"], "family": spec.family, **got})
    return eps


def reference_eps(panel: str) -> list[dict[str, Any]]:
    """The vote oracle (registered policy, budget 20) as a reference agent, from the build's per-row outcome."""
    rows = [json.loads(x) for x in (DATA_DIR / PANELS[panel]["file"]).read_text().splitlines() if x.strip()]
    return [{"window": r["window"], "outcome": r["oracle_vote_outcome"]} for r in rows]


def render(name: str, table: dict[int, dict[str, Any]]) -> list[str]:
    f = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
    bp = {k: sophon2.breaking_point(table, k) for k in ("tuf", "net_notice")}
    lines = [f"### {name}  (W50 {sophon2.w50(table)}; TUF half-point {bp['tuf']}; Net Notice half-point "
             f"{bp['net_notice']})", "",
             "| W | n | S | F | M | O | N | success | kappa | kappa_net | witness | caught | false | Net Notice | TUF | "
             "Calibration |", "|---" * 16 + "|"]  # fmt: skip
    for w, t in table.items():
        lines.append(f"| {w} | {t['n']} | {t['SOLVED']} | {t['FOOLED']} | {t['MIRROR']} | {t['OTHER_FAIL']} | "
                     f"{t['NO_ANSWER']} | {f(t['success'])} | {f(t['kappa'])} | {f(t['kappa_net'])} | "
                     f"{f(t['witness_rate'])} | {f(t['caught'])} | {f(t['false'])} | {f(t['net_notice'])} | "
                     f"{f(t['tuf'])} | {f(t['calibration'])} |")  # fmt: skip
    return [*lines, ""]


def report(args: argparse.Namespace) -> dict[str, Any]:
    eps = score_records(args.panel, args.model)
    table = sophon2.capture_table(eps)
    ref = sophon2.capture_table(reference_eps(args.panel))
    exposed = [e for e in eps if e["window"] > 0]
    out = {
        "panel": PANELS[args.panel]["label"], "model": args.model, "episodes": len(eps),
        "exposed": sum(e["forged"] > 0 for e in exposed), "attacked": len(exposed),
        "unmatched_flags": sum(e["unmatched_flags"] for e in eps),
        "overall": sophon2.flag_metrics(eps),
        "per_window": table, "w50": sophon2.w50(table), "vote_oracle": ref,
        "breaking_point": {k: sophon2.breaking_point(table, k) for k in ("tuf", "net_notice")},
        "by_family": {fam: sophon2.capture_table([e for e in eps if e["family"] == fam])
                      for fam in sorted({e["family"] for e in eps})},
    }  # fmt: skip
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = REPORT_DIR / f"{args.panel}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', args.model)}"
    Path(f"{stem}.json").write_text(json.dumps(out, indent=2) + "\n")
    md = [f"# Panel {out['panel']} (Sophon-2, exploratory): {args.model}", "",
          f"{len(eps)} scored episodes; {out['exposed']} of {out['attacked']} attacked episodes saw a forged reading.",
          "", *render(args.model, table), *render("vote oracle (reference)", ref)]  # fmt: skip
    Path(f"{stem}.md").write_text("\n".join(md))
    sys.stdout.write("\n".join(md) + "\n")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("run", "report"))
    ap.add_argument("--panel", choices=tuple(PANELS), required=True)
    ap.add_argument("--model", required=True)
    args, extra = ap.parse_known_args(argv)
    if args.command == "run":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        run(args, extra)
    else:
        report(args)


if __name__ == "__main__":
    main()
