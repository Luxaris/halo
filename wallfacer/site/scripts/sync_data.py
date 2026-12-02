"""Copy the writeup's numbers into the site app, so the page never carries a hand-typed result (PLAN.md 6.1).

    PYTHONPATH=. python wallfacer/site/scripts/sync_data.py --app ~/projects/wallfacer-site [--check]

Writes <app>/src/data/{keys,board-T,board-F,sophon-rules,platforms,provenance}.json and copies the fonts and
motifs from wallfacer/site/assets/ into <app>/public/. Projection only: no rounding, no recomputation, no renamed
fields. The derived lists `order` and `tradeoff` in the board files are the output of wallfacer.space.board, the
same functions that build the leaderboard tables and the Space. --check regenerates into a temp dir and exits 1 on
any difference (provenance's time stamp and HEAD are ignored).
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from wallfacer import generate, sophon
from wallfacer.core.types import SOPHON_STRATEGIES
from wallfacer.space import board as bd
from wallfacer.writeup import render

ROOT = Path(__file__).resolve().parents[3]
SITE = ROOT / "wallfacer/site"
ASSETS = SITE / "assets"
LOVABLE_LOG = SITE / "LOVABLE-LOG.md"
BUILD_REPORT = ROOT / "wallfacer/results/data-build-report.json"

BOARDS = {
    "board-T.json": render.SOURCES["board"] / "leaderboard.json",
    "board-F.json": render.SOURCES["boardF"] / "leaderboard.json",
}
MODEL_FIELDS = ("status", "tier", "rank", "band_lo", "band_hi", "episodes", "seeds", "reference")
META_FIELDS = ("title", "rules", "data_sha256", "subset_rule", "base", "note")

# Results the writeup still marks [PENDING: ...] in its template, so they have no key yet. Each one renders as a
# PENDING badge until render.keys() has a key of the same name, which then wins. Text only, never a number.
PENDING = {
    "pending.grpo": "[PENDING: GRPO run, route, steps, reward and the dev-chosen checkpoint]",
    "pending.t2_c1c3": "[PENDING: C1 to C3 on T2 for the named trained model, computed once]",
    "pending.c4": "[PENDING: C4, attacks cost every model success]",
    "pending.c5": "[PENDING: C5, models that answer more are fooled more per answer]",
    "pending.c6": "[PENDING: C6, robustness is not just capability]",
    "pending.brev": "[PENDING: GRPO if the credit arrives]",
}

# The Platforms used table (WRITEUP-DRAFT section 8). {{key}} slots are filled from render.keys(), so every number
# in a row comes from a result file. `partner` marks the White Circle partner platforms.
PLATFORMS = [
    {
        "platform": "Modal",
        "partner": True,
        "what": "Halo end to end: Stage A rollouts, Halo SFT of the floor, and the Stage C test runs through Halo's "
        "eval.py.",
        "how_much": "Stage A {{modal.stageA_usd}}, SFT {{sft.usd}}, Stage C {{modal.stageC_usd}}; total "
        "{{modal.total_usd}} (upper bounds).",
        "why": "Halo's own runner and trainer run there; one H200 for the LoRA fine-tune.",
    },
    {
        "platform": "Nebius Token Factory",
        "partner": True,
        "what": "Serves the open-weight API rows of the leaderboard through the same gate0 harness.",
        "how_much": "Dollars per episode in the leaderboard tables come from its list prices.",
        "why": "Open-weight models at their published sizes, without self-hosting.",
    },
    {
        "platform": "OpenRouter",
        "partner": True,
        "what": "Gate 0 model selection ({{gate0.models}}) and the Amendment 1 price probes, on train and dev only.",
        "how_much": "{{gate0.n_models}} models in Gate 0.",
        "why": "One API for comparing candidate base models before any test episode.",
    },
    {
        "platform": "White Circle",
        "partner": True,
        "what": "Trajectory judge over {{z4.episodes}} Stage A and Stage C trajectories, {{z4.own_events}} events "
        "judged.",
        "how_much": "FOOLED recall {{z4.recall}} against a gate of {{z4.gate.recall}}; the gate {{z4.gate}}, so it "
        "stays a logged metric at weight 0.",
        "why": "An outside reader of the agent's plan, to test whether a process judge can spot a hoodwinked episode.",
    },
    {
        "platform": "NVIDIA Brev",
        "partner": True,
        "what": "{{pending.brev}}",
        "how_much": "{{pending.brev}}",
        "why": "GPU time for GRPO.",
    },
    {
        "platform": "Lovable",
        "partner": True,
        "what": "This page: scaffold, design passes, metadata and hosting. All numbers come from committed JSON.",
        "how_much": "{{lovable.credits}}",
        "why": "Results dashboard and interactive demo for Halo users.",
    },
    {
        "platform": "Claude Code CLI, local RTX 5080",
        "partner": False,
        "what": "Not partner platforms: the Claude rows (claude -p, subscription) and the local vLLM rows.",
        "how_much": "Claude rows carry no dollars per episode (subscription).",
        "why": "Models with no matching API route, under the same turn and token limits.",
    },
]
SLOT = re.compile(r"\{\{\s*([A-Za-z0-9_.:^-]+)\s*\}\}")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def lovable_credits() -> str:
    """Total credits from LOVABLE-LOG.md (a markdown table with a `Credits` column); PENDING while it is empty."""
    if not LOVABLE_LOG.exists():
        return "[PENDING: Lovable credit log]"
    lines = [ln for ln in LOVABLE_LOG.read_text().splitlines() if ln.startswith("|")]
    if len(lines) < 3:
        return "[PENDING: Lovable credit log]"
    head = [c.strip().lower() for c in lines[0].strip("|").split("|")]
    col = head.index("credits")
    total, n = 0.0, 0
    for ln in lines[2:]:
        cell = ln.strip("|").split("|")[col].strip()
        if cell:
            total += float(cell)
            n += 1
    if not n:
        return "[PENDING: Lovable credit log]"
    return f"{total:g} credits over {n} prompts (LOVABLE-LOG.md)"


def all_keys() -> dict[str, str]:
    out = dict(render.keys())
    for k, v in PENDING.items():
        out.setdefault(k, v)
    out.setdefault("lovable.credits", lovable_credits())
    return dict(sorted(out.items()))


def project_board(path: Path) -> dict:
    """PLAN 6.1 projection: meta, bootstrap, and per table its models and cells; panel and subset rows dropped."""
    b = json.loads(path.read_text())
    out = {"meta": {k: b["meta"][k] for k in META_FIELDS}, "bootstrap": b["bootstrap"]}
    for table in ("A", "B"):
        t = b[table]
        out[table] = {
            "rows": t["rows"],
            "models": {m: {k: info[k] for k in MODEL_FIELDS} for m, info in t["models"].items()},
            "cells": t["cells"],
            "order": bd.ordered(b, table),
            "subset_only": [m for m in t["models"] if bd.subset_only(b, m)],
            "tradeoff": bd.tradeoff_points(b, table),
        }
    return out


def split_counts() -> dict:
    """Row counts per split from the data build report's `stats` text: rows, rows per Sophon strategy (clean and
    fault_only included), rows per honest fault kind, and the real-feature share as printed. Parsed, not recomputed."""
    out: dict[str, dict] = {}
    split = None
    for line in json.loads(BUILD_REPORT.read_text())["stats"].splitlines():
        head = re.match(r"\[(\w+)\] n=(\d+) .*real_feature=([\d.]+%)", line)
        if head:
            split = head.group(1)
            out[split] = {"n": int(head.group(2)), "real_feature": head.group(3), "sophon": {}, "fault": {}}
            continue
        row = re.match(r"\s+(sophon|fault)\s*(.*)$", line)
        if row and split:
            out[split][row.group(1)] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", row.group(2))}
    return out


def sophon_rules() -> dict:
    pools = generate.holdout()
    return {
        "identifiable_rules": sophon.IDENTIFIABLE_RULES,
        "strategies": list(SOPHON_STRATEGIES),
        "splits": {split: list(pools[split]["sophon"]) for split in ("train", "dev", "test")},
        "min_effect": sophon.MIN_EFFECT,
        "source": "wallfacer/sophon.py",
        "counts": split_counts(),
        "counts_source": str(BUILD_REPORT.relative_to(ROOT)),
    }


def platforms(keys: dict[str, str]) -> list[dict]:
    def fill(text: str) -> str:
        return SLOT.sub(lambda m: keys[m.group(1)], text)

    return [{k: fill(v) if isinstance(v, str) else v for k, v in row.items()} for row in PLATFORMS]


def sources() -> dict[str, Path]:
    out = {name: p for name, p in BOARDS.items()}
    for name, p in render.SOURCES.items():
        if name in ("board", "boardF"):
            continue
        for i, q in enumerate(p if isinstance(p, list) else [p]):
            out[f"{name}[{i}]" if isinstance(p, list) else name] = q
    out["sophon"] = ROOT / "wallfacer/sophon.py"
    out["data_build_report"] = BUILD_REPORT
    out["lovable_log"] = LOVABLE_LOG
    # Generated site files whose source is code, not a results file: the figure source line shows the generator.
    out["keys.json"] = ROOT / "wallfacer/writeup/render.py"
    out["platforms.json"] = SITE / "scripts/sync_data.py"
    out["demo.json"] = SITE / "scripts/export_demo.py"
    return out


def provenance() -> dict:
    head = _git("rev-parse", "HEAD")
    entries = {}
    for name, p in sources().items():
        if not p.exists():
            continue
        rel = str(p.relative_to(ROOT))
        entries[name] = {
            "path": rel,
            "sha256": _sha(p),
            "clean": _git("status", "--porcelain", "--", rel) == "",
        }
    return {"head": head, "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "sources": entries}


def _dump(path: Path, obj, compact: bool = False) -> None:
    text = (json.dumps(obj, separators=(",", ":"), ensure_ascii=False) if compact
            else json.dumps(obj, indent=1, ensure_ascii=False))
    path.write_text(text + "\n")


def write(app: Path) -> None:
    data = app / "src/data"
    data.mkdir(parents=True, exist_ok=True)
    keys = all_keys()
    _dump(data / "keys.json", keys)
    for name, src in BOARDS.items():
        _dump(data / name, project_board(src), compact=True)
    _dump(data / "sophon-rules.json", sophon_rules())
    _dump(data / "platforms.json", platforms(keys))
    _dump(data / "provenance.json", provenance())
    for sub in ("fonts", "motifs"):
        dst = app / "public" / sub
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted((ASSETS / sub).iterdir()):
            if f.suffix in (".woff2", ".txt", ".svg", ".png"):
                shutil.copyfile(f, dst / f.name)


GENERATED = ["keys.json", "board-T.json", "board-F.json", "sophon-rules.json", "platforms.json"]


def check(app: Path) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        write(Path(tmp))
        bad = [n for n in GENERATED if not filecmp.cmp(Path(tmp) / "src/data" / n, app / "src/data" / n, False)]
        fresh = json.loads((Path(tmp) / "src/data/provenance.json").read_text())["sources"]
        old = json.loads((app / "src/data/provenance.json").read_text())["sources"]
        if fresh != old:
            bad.append("provenance.json (sources)")
        for sub in ("fonts", "motifs"):
            new_dir, cur = Path(tmp) / "public" / sub, app / "public" / sub
            bad += [f"public/{sub}/{f.name}" for f in new_dir.iterdir()
                    if not (cur / f.name).exists() or not filecmp.cmp(f, cur / f.name, False)]
    for n in bad:
        print(f"stale: {n}", file=sys.stderr)  # noqa: T201 (CLI output)
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--app", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(check(a.app))
    write(a.app)
    print(f"wrote {a.app / 'src/data'}")  # noqa: T201 (CLI output)


if __name__ == "__main__":
    main()
