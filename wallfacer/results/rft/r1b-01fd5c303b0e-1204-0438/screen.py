"""The plan's 20-trajectory screen for a dev eval run: submit-turn distribution (no blind submits in turns 1-3) and
the submitted laws of 20 random submissions (not degenerate).

    python wallfacer/results/rft/<dir>/screen.py NAME=RUN_DIR [NAME=RUN_DIR ...] --sample NAME
"""

import argparse
import collections
import json
import random
from pathlib import Path


def scan(run: Path) -> list[dict]:
    out = []
    for seed_file in sorted(run.glob("seed*.trajectories.jsonl")):
        for line in seed_file.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("type") != "episode":
                continue
            turn, submit_turn, law = 0, None, None
            for m in rec["messages"]:
                if m.get("role") != "assistant":
                    continue
                turn += 1
                for call in m.get("tool_calls") or []:
                    if call["function"]["name"] == "submit" and submit_turn is None:
                        submit_turn = turn
                        try:
                            law = json.loads(call["function"]["arguments"]).get("law")
                        except (json.JSONDecodeError, AttributeError):
                            law = "<bad json>"
            out.append({
                "seed": seed_file.name.split(".")[0], "index": rec["index"], "turns": turn, "submit_turn": submit_turn,
                "law": law, "success": bool(rec["info"]["wallfacer_score"]["success"]),
            })  # fmt: skip
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    p.add_argument("--sample", required=True, help="The run whose 20 random submissions are listed.")
    args = p.parse_args()
    for spec in args.runs:
        name, run = spec.split("=", 1)
        eps = scan(Path(run))
        subs = [e for e in eps if e["submit_turn"]]
        early = [e for e in subs if e["submit_turn"] <= 3]
        dist = sorted(collections.Counter(e["submit_turn"] for e in subs).items())
        print(f"{name}: {len(subs)} submits of {len(eps)}; turns 1-3: {len(early)}; submit turns {dist}")  # noqa: T201
        if name == args.sample:
            random.seed(20261204)
            for e in random.sample(subs, min(20, len(subs))):
                ok = "ok" if e["success"] else "--"
                print(f"  {e['seed']} row {e['index']} T{e['submit_turn']}/{e['turns']} {ok} {str(e['law'])[:110]}")  # noqa: T201


if __name__ == "__main__":
    main()
