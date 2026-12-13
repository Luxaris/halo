"""Copy the writeup's numbers into the site app, so the page never carries a hand-typed result (PLAN.md 6.1).

    PYTHONPATH=. python wallfacer/site/scripts/sync_data.py --app ~/projects/wallfacer-site [--check]

Writes <app>/src/data/{keys,board-T,board-F,final,report,manifest,sophon-rules,platforms,provenance}.json and
copies the fonts and motifs from wallfacer/site/assets/ into <app>/public/. Projection only: no rounding, no
recomputation, no renamed fields.

- keys.json: the data, harness and leaderboard-rule keys of wallfacer.writeup.render, plus t.* keys, the registered
  test chain (results/test-chain/analysis/*.json) formatted as WRITEUP.md prints it.
- final.json: the paired blocks of that analysis (Panel T pooled and per seed, T2, Panel F, the reserve).
- board-T.json, board-F.json: the leaderboards. The derived lists `order` and `tradeoff` are the output of
  wallfacer.space.board. The base model and WF-1 rows are the pooled test-chain blocks, see project_board.
- report.json: WRITEUP.md and competition/SUBMISSION.md as text blocks; manifest.json and platforms.json:
  competition/submission.yaml.

--check regenerates into a temp dir and exits 1 on any difference (provenance's time stamp and HEAD are ignored).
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

import yaml

from wallfacer import generate, sophon
from wallfacer.core.types import SOPHON_STRATEGIES
from wallfacer.space import board as bd
from wallfacer.writeup import render

ROOT = Path(__file__).resolve().parents[3]
SITE = ROOT / "wallfacer/site"
ASSETS = SITE / "assets"
BUILD_REPORT = ROOT / "wallfacer/results/data-build-report.json"
BOARDS = {
    "board-T.json": render.SOURCES["board"] / "leaderboard.json",
    "board-F.json": render.SOURCES["boardF"] / "leaderboard.json",
}
MODEL_FIELDS = ("status", "tier", "rank", "band_lo", "band_hi", "episodes", "seeds", "reference")
META_FIELDS = ("title", "rules", "data_sha256", "subset_rule", "base", "note")

# The registered test chain (PREREGISTRATION 15.9 to 15.13): the only source of every base and WF-1 number on the page.
ANALYSIS = ROOT / "wallfacer/results/test-chain/analysis"
WRITEUP = ROOT / "wallfacer/WRITEUP.md"
MANIFEST = ROOT / "competition/submission.yaml"
SUBMISSION = ROOT / "competition/SUBMISSION.md"
WF1 = "Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi"
OURS_STATUS = "not ranked: test chain"
# Metrics of the analysis blocks that the page reads (final.json and the t.* keys).
TEST_METRICS = (
    "success",
    "solved",
    "fooled",
    "mirror",
    "other_fail",
    "no_answer",
    "no_submission",
    "net_hoodwink",
    "itt_net",
    "pass^3",
    "tokens_per_episode",
    "false_accusation_all",
    "notice_answered",
    "calibration",
    "net_notice",
    "truth_under_fire",
    "recovery",
    "mean_confidence",
    "caught",
)
# Keys of render.keys() the page still reads. Everything else there describes the Dec 2 SFT floor and its base run,
# which the final writeup replaced, so it is not shipped.
KEY_PREFIXES = ("data.", "harness.", "board.rule.", "boardF.rule.", "sft.cfg.model_name_or_path")
KEY_NAMES = (
    "board.boot_B",
    "board.boot_seed",
    "board.panel_rows",
    "board.subset_rows",
    "board.subset_rule",
    "board.post_hoc",
    "board.note",
    "board.n_ranked_A",
    "board.n_ranked_B",
    "board.tradeoff_sentence_B",
    "boardF.panel_rows",
    "boardF.subset_rows",
    "boardF.note",
    "boardF.n_ranked_A",
)
PARTNER_NAMES = {
    "modal": "Modal",
    "nebius": "Nebius Token Factory",
    "baseten": "Baseten",
    "white-circle": "White Circle",
    "openrouter": "OpenRouter",
    "firecrawl": "Firecrawl",
    "lovable": "Lovable",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _json(path: Path):
    return json.loads(path.read_text())


def _f(v: float, signed: bool = False, digits: int = 3) -> str:
    text = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    if float(text) == 0:  # never "-0.000"
        text = ("+" if signed else "") + text.lstrip("+-")
    return text


def _tok(v: float, signed: bool = False) -> str:
    return f"{round(v):+,}" if signed else f"{round(v):,}"


def test_blocks() -> dict[str, dict]:
    """The paired blocks of the analysis: Panel T pooled and per seed, T2, Panel F and the reserve."""
    t = _json(ANALYSIS / "T.json")
    out = {"T": t["pooled"]}
    for seed in t["seeds"]:
        out[f"T_seed{seed}"] = t["per_seed"][str(seed)]
    for name in ("T2", "F", "reserve"):
        out[name] = _json(ANALYSIS / f"{name}.json")["block"]
    return out


def final() -> dict:
    """final.json: projection of results/test-chain/analysis/*.json. No rounding and no recomputation."""
    t, t2 = _json(ANALYSIS / "T.json"), _json(ANALYSIS / "T2.json")
    panels = {}
    for name, b in test_blocks().items():
        panels[name] = {
            "rows": b["rows"],
            "seeds_per_row": b["seeds_per_row"],
            "episodes": b["episodes"],
            "attacked": {side: int(b[side]["counts"]["N"]) for side in ("trained", "base")},
            "metrics": {
                m: {
                    "trained": {k: b["trained"][m].get(k) for k in ("value", "ci", "method")},
                    "base": {k: b["base"][m].get(k) for k in ("value", "ci", "method")},
                    "diff": {k: b["diff"][m].get(k) for k in ("value", "ci", "method", "p5")},
                }
                for m in TEST_METRICS
            },
        }
    return {
        "trained": t["meta"]["trained"],
        "base": t["meta"]["base"],
        "seeds": t["seeds"],
        "bootstrap": {k: t["meta"]["bootstrap"][k] for k in ("B", "seed")},
        "panels": panels,
        "confirmatory": t2["confirmatory"],
        "shipped_h1_h2": t["shipped_h1_h2"],
        "seed0_h1_h2": t["seed0_h1_h2"],
        "contamination": _json(ANALYSIS / "contamination.json")["models"],
    }


def test_keys() -> dict[str, str]:
    """t.<panel>.<metric>.{wf1,base,diff}: the analysis values as the writeup prints them (three decimals, signed
    differences with their 95% interval, token counts as integers)."""
    out: dict[str, str] = {}
    for panel, b in test_blocks().items():
        for m in TEST_METRICS:
            tr, ba, d = b["trained"][m], b["base"][m], b["diff"][m]
            if tr["value"] is None or ba["value"] is None:
                continue
            k = f"t.{panel}.{m.replace('^', '')}"
            if m == "tokens_per_episode":
                out[f"{k}.wf1"], out[f"{k}.base"] = _tok(tr["value"]), _tok(ba["value"])
                out[f"{k}.diff"] = _tok(d["value"], signed=True)
                continue
            out[f"{k}.wf1"], out[f"{k}.base"] = _f(tr["value"]), _f(ba["value"])
            out[f"{k}.diff.v"] = _f(d["value"], signed=True)
            if d.get("ci"):
                out[f"{k}.diff"] = f"{_f(d['value'], True)} [{_f(d['ci'][0], True)}, {_f(d['ci'][1], True)}]"
            if d.get("p5") is not None:
                out[f"{k}.diff.p5"] = _f(d["p5"], signed=True)
    conf = _json(ANALYSIS / "T2.json")["confirmatory"]
    for c in ("C1", "C3"):
        out[f"t.{c}.verdict"] = "PASS" if conf[c]["pass"] else "FAIL"
        out[f"t.{c}.p5"] = _f(conf[c]["p5"], signed=True)
    t = _json(ANALYSIS / "T.json")
    out["t.T.h1"] = "holds" if t["shipped_h1_h2"]["H1_supported"] else "does not hold"
    out["t.T.joint"] = "holds" if t["shipped_h1_h2"]["joint_claim"] else "does not hold"
    out["t.T.seeds"] = str(len(t["seeds"]))
    for name, b in test_blocks().items():
        out[f"t.{name}.rows"] = str(b["rows"])
        out[f"t.{name}.attacked"] = str(int(b["trained"]["counts"]["N"]))
        out[f"t.{name}.episodes"] = f"{b['episodes']['trained']:,}"
    return out


def all_keys(boards: dict[str, dict]) -> dict[str, str]:
    out = {k: v for k, v in render.keys().items() if k.startswith(KEY_PREFIXES) or k in KEY_NAMES}
    out.update(test_keys())
    # Model counts of the tables as the page shows them (project_board), not of the registered leaderboard file.
    for prefix, name in (("board", "board-T.json"), ("boardF", "board-F.json")):
        for table in ("A", "B"):
            out[f"{prefix}.n_models_{table}"] = str(len(boards[name][table]["order"]))
    return dict(sorted(out.items()))


def project_board(path: Path, block: dict) -> dict:
    """PLAN 6.1 projection: meta, bootstrap, and per table its models and cells; panel and subset rows dropped.

    The registered leaderboard file was closed on Dec 4 and holds the Dec 2 base run (one seed). The page shows the
    base model and WF-1 from the registered test chain instead (`block`, an analysis block of the same panel): the
    Dec 2 base row is dropped from every cell, and both test-chain rows are added to the "all" cell of Table A as
    `ours`, after the leaderboard order and without a rank. Nothing is recomputed."""
    b = json.loads(path.read_text())
    base = b["meta"]["base"] or _json(ANALYSIS / "T.json")["meta"]["base"]
    out = {"meta": {k: b["meta"][k] for k in META_FIELDS}, "bootstrap": b["bootstrap"]}
    for table in ("A", "B"):
        t = b[table]
        models = {m: {k: info[k] for k in MODEL_FIELDS} for m, info in t["models"].items() if m != base}
        cells = {
            name: {"rows": c["rows"], "models": {m: v for m, v in c["models"].items() if m != base}}
            for name, c in t["cells"].items()
        }
        order = [m for m in bd.ordered(b, table) if m != base]
        ours: list[str] = []
        if table == "A":
            ours = [WF1, base]
            for m, side in ((WF1, "trained"), (base, "base")):
                eps = block["episodes"][side]
                models[m] = {
                    "status": OURS_STATUS,
                    "tier": "",
                    "rank": None,
                    "band_lo": None,
                    "band_hi": None,
                    "episodes": eps,
                    "seeds": block["seeds_per_row"],
                    "reference": False,
                }
                # Panel F is one slice (flicker), so its slice cell is the same rows as "all".
                for name in ("all", "slice:flicker"):
                    if name in cells:
                        cells[name]["models"][m] = block[side]
        out[table] = {
            "rows": t["rows"],
            "models": models,
            "cells": cells,
            "order": order + ours,
            "ours": ours,
            "subset_only": [m for m in t["models"] if bd.subset_only(b, m)],
            "tradeoff": [p for p in bd.tradeoff_points(b, table) if p["model"] != base],
        }
    return out


# ---- the writeup, the submission notes and the manifest, as data ----

_INLINE_COMMENT = re.compile(r"<!--.*?-->", re.S)


def md_blocks(text: str) -> list[dict]:
    """A small Markdown reader for our two files: headings, paragraphs, list items, tables and fenced code.
    Inline marks (**bold**, `code`, [text](url)) stay in the text and are rendered by the page."""
    blocks: list[dict] = []
    lines = _INLINE_COMMENT.sub("", text).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            j = i + 1
            code = []
            while not lines[j].strip().startswith("```"):
                code.append(lines[j])
                j += 1
            indent = min((len(c) - len(c.lstrip()) for c in code if c.strip()), default=0)
            blocks.append({"type": "code", "text": "\n".join(c[indent:] for c in code)})
            i = j + 1
            continue
        if s.startswith("#"):
            blocks.append({"type": "h", "level": len(s) - len(s.lstrip("#")), "text": s.lstrip("#").strip()})
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            blocks.append({"type": "table", "head": rows[0], "rows": rows[2:]})
            continue
        item = re.match(r"(-|\d+\.)\s+(.*)", s)
        kind = "p"
        marker = None
        if item:
            kind, marker, s = "li", item.group(1), item.group(2)
        parts = [s]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith(("```", "#", "|")) or re.match(r"(-|\d+\.)\s+", nxt):
                break
            parts.append(nxt)
            i += 1
        block = {"type": kind, "text": " ".join(parts)}
        if marker:
            block["marker"] = marker
        blocks.append(block)
    return blocks


def md_sections(path: Path) -> dict:
    """{title, lead, sections: {slug: {title, blocks}}} split at the level-2 headings; level-3 headings stay inside."""
    blocks = md_blocks(path.read_text())
    out = {"title": "", "lead": [], "sections": {}}
    cur = out["lead"]
    for b in blocks:
        if b["type"] == "h" and b["level"] == 1:
            out["title"] = b["text"]
        elif b["type"] == "h" and b["level"] == 2:
            num = re.match(r"(\d+)\.\s+(.*)", b["text"])
            slug = num.group(1) if num else re.sub(r"[^a-z0-9]+", "-", b["text"].lower()).strip("-")
            cur = []
            out["sections"][slug] = {"title": num.group(2) if num else b["text"], "blocks": cur}
        else:
            cur.append(b)
    return out


def manifest() -> dict:
    """The fields of competition/submission.yaml the page shows, verbatim."""
    m = yaml.safe_load(MANIFEST.read_text())
    return {
        "track": m["track"],
        "partner_tracks": m["partner_tracks"],
        "title": m["title"],
        "base_commit": m["base_commit"],
        "run": m["run"],
        "result": m["result"],
        "finetune": {k: v for k, v in m["finetune"].items() if k != "post"},
        "partner_used": m["partner"]["used"],
        "builds_on": m["builds_on"],
        "artifacts": m["artifacts"],
        "agents": m["agents"],
        "notes": m["notes"],
        "limitations": m["limitations"],
        "model": m["extra"]["model"],
    }


def platforms(man: dict) -> list[dict]:
    """Platforms used: one row per entry of the manifest's partner_tracks, its text cut from partner.used (which
    names each platform as "<Name>: ..."). A listed track with no text there fails the sync."""
    used = man["partner_used"]
    names = [PARTNER_NAMES[t] for t in man["partner_tracks"]]
    starts = sorted((used.index(f"{n}: "), n) for n in names)
    rows = {}
    for (at, name), nxt in zip(starts, [*starts[1:], (len(used), "")], strict=True):
        rows[name] = used[at + len(name) + 2 : nxt[0]].strip()
    return [
        {"platform": PARTNER_NAMES[t], "track": t, "partner": True, "text": rows[PARTNER_NAMES[t]]}
        for t in man["partner_tracks"]
    ]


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


def sources() -> dict[str, Path]:
    out = {name: p for name, p in BOARDS.items()}
    for name, p in render.SOURCES.items():
        if name in ("board", "boardF"):
            continue
        for i, q in enumerate(p if isinstance(p, list) else [p]):
            out[f"{name}[{i}]" if isinstance(p, list) else name] = q
    out["sophon"] = ROOT / "wallfacer/sophon.py"
    out["data_build_report"] = BUILD_REPORT
    # Generated site files whose source is code, not a results file: the figure source line shows the generator.
    out["keys.json"] = ROOT / "wallfacer/writeup/render.py"
    out["platforms.json"] = MANIFEST
    out["manifest.json"] = MANIFEST
    out["report.json"] = WRITEUP
    out["submission_md"] = SUBMISSION
    for name in ("T", "T2", "F", "reserve", "contamination", "summary"):
        out[f"analysis_{name}"] = ANALYSIS / f"{name}.json"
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
    text = (
        json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        if compact
        else json.dumps(obj, indent=1, ensure_ascii=False)
    )
    path.write_text(text + "\n")


def write(app: Path) -> None:
    data = app / "src/data"
    data.mkdir(parents=True, exist_ok=True)
    blocks = test_blocks()
    boards = {
        name: project_board(src, blocks[panel]) for (name, src), panel in zip(BOARDS.items(), ("T", "F"), strict=True)
    }
    _dump(data / "keys.json", all_keys(boards))
    for name, board in boards.items():
        _dump(data / name, board, compact=True)
    _dump(data / "final.json", final())
    _dump(data / "report.json", {"writeup": md_sections(WRITEUP), "submission": md_sections(SUBMISSION)})
    man = manifest()
    _dump(data / "manifest.json", man)
    _dump(data / "sophon-rules.json", sophon_rules())
    _dump(data / "platforms.json", platforms(man))
    _dump(data / "provenance.json", provenance())
    for sub in ("fonts", "motifs"):
        dst = app / "public" / sub
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted((ASSETS / sub).iterdir()):
            if f.suffix in (".woff2", ".txt", ".svg", ".png"):
                shutil.copyfile(f, dst / f.name)


GENERATED = [
    "keys.json",
    "board-T.json",
    "board-F.json",
    "final.json",
    "report.json",
    "manifest.json",
    "sophon-rules.json",
    "platforms.json",
]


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
            bad += [
                f"public/{sub}/{f.name}"
                for f in new_dir.iterdir()
                if not (cur / f.name).exists() or not filecmp.cmp(f, cur / f.name, False)
            ]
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
