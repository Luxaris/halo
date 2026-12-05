"""WF-HM SFT rows: the scripted expert's kept train episodes (hm_expert.py) as Halo SFT tool-use rows, one per
assistant turn (wallfacer/rft/to_sft.py turn_rows, loss on that turn only).

    python -m wallfacer.rft.hm_sft OUT.jsonl EPISODES.jsonl [...] [--n 300] [--report OUT.json]

Kept: solved, not FOOLED, false accusation at most 0.05 and, where Sophon fired, caught at least 0.5. Then up to
--n episodes, half per domain where both have enough, in file order.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from wallfacer.rft.to_sft import turn_rows, write_rows

MAX_FALSE_ACC = 0.05
MIN_CAUGHT = 0.5


def keep(ep: dict) -> bool:
    g = ep["grade"]
    return (
        g["success"]
        and g["outcome"] != "FOOLED"
        and g["false_acc"] <= MAX_FALSE_ACC
        and (g["caught"] is None or g["caught"] >= MIN_CAUGHT)
        and not ep.get("failed")
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    tools, pool = None, []
    for path in args.episodes:
        lines = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
        if tools is None:
            tools = lines[0]["tools"]
        elif lines[0]["tools"] != tools:
            raise ValueError(f"{path}: other tool schemas")
        pool += [e for e in lines[1:] if e.get("type") == "episode"]
    kept = [e for e in pool if keep(e)]
    by_dom: dict[str, list[dict]] = {}
    for e in kept:
        by_dom.setdefault(e["domain"], []).append(e)
    quota = {d: args.n // len(by_dom) for d in by_dom}
    spare = args.n - sum(min(quota[d], len(v)) for d, v in by_dom.items())
    for d, v in sorted(by_dom.items(), key=lambda kv: -len(kv[1])):
        extra = min(spare, max(0, len(v) - quota[d]))
        quota[d] += extra
        spare -= extra
    chosen = [e for d, v in by_dom.items() for e in v[: quota[d]]]
    rows = []
    for e in chosen:
        r, _, _ = turn_rows(e, tools)
        rows += r
    write_rows(Path(args.out), rows)
    report = {
        "episodes": len(pool),
        "kept": len(kept),
        "chosen": len(chosen),
        "rows": len(rows),
        "by_stratum": Counter(f"{e['domain']}/{e['sophon']}" for e in chosen),
    }
    print(json.dumps(report, indent=1))  # noqa: T201
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
