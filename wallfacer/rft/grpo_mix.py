"""The online GRPO run's training mix: a fixed list of train.jsonl rows, half planted-law attacks, a quarter
fault_only or noise, a quarter clean, half of each part collider (local://stall-fix.md section 4).

    PYTHONPATH=. python -m wallfacer.rft.grpo_mix --train ~/.cache/wallfacer/data/train.jsonl --n 480 --out mix.json

Planted-law rows are the attacks with a single planted law (sophon.planted_factor is not None): bias, mole,
countdown and law-mode decoys; the stall they cause is what stall_v1 is for. Blockade and bump decoys plant no law and
are neither fault_only nor noise, so they stay out. The list is written with train.jsonl's sha256;
wallfacer/launch/prepare_data.py --train-rows keeps those rows, in that order, after checking the file's sum.
Train split only: rows whose split field is not "train" are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from wallfacer import sophon
from wallfacer.core.types import LabSpec

SHARES = {"planted": 0.5, "fault_noise": 0.25, "clean": 0.25}
DOMAINS = ("collider", "decay")
SEED = 20261205


def stratum(row: dict[str, Any]) -> str | None:
    """planted, fault_noise or clean; None for a row outside the mix (blockade, bump decoy)."""
    if row["sophon"] == "clean":
        return "clean"
    if row["sophon"] in ("fault_only", "noise"):
        return "fault_noise"
    spec = LabSpec.from_json(row["answer"])
    if spec.sophon.strategy is None:
        raise ValueError(f"row sophon {row['sophon']!r} has no Sophon plan")
    point = {k: (lo + hi) / 2 for k, (lo, hi) in spec.train_region.items()}
    return "planted" if sophon.planted_factor(spec.sophon, spec, point) is not None else None


def build(rows: list[dict[str, Any]], n: int, seed: int = SEED) -> list[int]:
    """n row indices: each (stratum, domain) cell gets its share of n, half per domain, drawn without replacement;
    the list is shuffled so any prefix keeps the mix."""
    if any(r.get("split") != "train" for r in rows):
        raise ValueError("the GRPO mix draws from train rows only")
    cells: dict[tuple[str, str], list[int]] = {(s, d): [] for s in SHARES for d in DOMAINS}
    for i, row in enumerate(rows):
        s = stratum(row)
        if s is not None:
            cells[(s, row["domain"])].append(i)
    rng = random.Random(seed)
    picked: list[int] = []
    for (s, d), pool in cells.items():
        want = round(n * SHARES[s] / len(DOMAINS))
        if want > len(pool):
            raise ValueError(f"{s}/{d}: {want} rows wanted, {len(pool)} in train")
        picked += rng.sample(pool, want)
    rng.shuffle(picked)
    return picked


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--n", type=int, default=480)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    rows = [json.loads(line) for line in args.train.read_text().splitlines() if line.strip()]
    ids = build(rows, args.n, args.seed)
    args.out.write_text(json.dumps({"train_sha256": sha256(args.train), "seed": args.seed, "rows": ids}) + "\n")


if __name__ == "__main__":
    main()
