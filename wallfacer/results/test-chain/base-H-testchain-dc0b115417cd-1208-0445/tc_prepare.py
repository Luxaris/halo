"""Test chain (PREREGISTRATION 15.9): hash-check every panel against wallfacer/data/SHA256SUMS, cut it into chunks of
at most 50 rows and write the job list the VM runner (tc_vm.sh) works through, in priority order.

    python3 tc_prepare.py WORKDIR

WORKDIR/data/*.jsonl  chunk files (and dev.smoke.jsonl, 2 dev rows)
WORKDIR/jobs.tsv      name, model, split, data file, rows, seed, run dir; base and WF-1 adjacent so pairs finish together
WORKDIR/hashes.json   the checked hashes
"""

import hashlib
import json
import sys
from pathlib import Path

REPO = Path.home() / "projects/Wallfacer"
DATA = Path.home() / ".cache/wallfacer/data"
BASE = "Qwen/Qwen3.6-35B-A3B"
WF1 = "Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi"
TAG = {BASE: "base", WF1: "wf1"}
CHUNK = 50

# panel -> (file, SHA256SUMS name or the committed H hash, eval.py split)
H_SHA = "6488099df638699a32537afad19601b29b42ee0ab6d554d458927aab5729da2b"
PANELS = {
    "test": (DATA / "test.jsonl", "test.jsonl", "test"),
    "t2": (DATA / "t2.jsonl", "t2.jsonl", "test"),
    "flicker": (DATA / "flicker.jsonl", "flicker.jsonl", "flicker"),
    "reserve": (DATA / "reserve/test_reserve.jsonl", "reserve/test_reserve.jsonl", "test"),
    "H": (REPO / "wallfacer/results/win/rows/H.jsonl", None, "train"),
    "dev": (DATA / "dev.jsonl", "dev.jsonl", "dev"),
}
ROWS = {"test": 200, "t2": 600, "flicker": 50, "reserve": 100, "H": 150, "dev": 100}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    w = Path(sys.argv[1])
    (w / "data").mkdir(parents=True, exist_ok=True)
    sums = dict(
        reversed(line.split(maxsplit=1)) for line in (REPO / "wallfacer/data/SHA256SUMS").read_text().splitlines()
    )
    lines, hashes = {}, {}
    for panel, (path, name, _) in PANELS.items():
        want = sums[name] if name else H_SHA
        got = sha(path)
        if got != want:
            raise SystemExit(f"{panel}: {path} sha256 {got} != {want}")
        lines[panel] = [x for x in path.read_text().splitlines() if x.strip()]
        if len(lines[panel]) != ROWS[panel]:
            raise SystemExit(f"{panel}: {len(lines[panel])} rows, expected {ROWS[panel]}")
        hashes[panel] = {"file": str(path), "sha256": got, "rows": len(lines[panel])}

    def chunks(panel: str) -> list[tuple[str, int]]:
        out = []
        for a in range(0, len(lines[panel]), CHUNK):
            part = lines[panel][a : a + CHUNK]
            f = f"{panel}.r{a:03d}-{a + len(part) - 1:03d}.jsonl"
            (w / "data" / f).write_text("".join(x + "\n" for x in part))
            out.append((f, len(part)))
        return out

    smoke = "dev.smoke.jsonl"
    (w / "data" / smoke).write_text("".join(x + "\n" for x in lines["dev"][:2]))
    jobs = []

    def add(panel: str, seed: int, models: tuple[str, ...] = (BASE, WF1)) -> None:
        split = PANELS[panel][2]
        for f, n in chunks(panel):
            for m in models:
                stem = f.removesuffix(".jsonl")
                jobs.append((f"seed{seed}.{stem}", m, split, f, n, seed, f"{TAG[m]}-{panel}"))

    # Priority: Panel T seed 0, T2 (C1, C3), Panel T seeds 1 and 2, Panel F, reserve, then base on H (exploratory).
    add("test", 0)
    add("t2", 0)
    add("test", 1)
    add("test", 2)
    add("flicker", 0)
    add("reserve", 0)
    add("H", 0, (BASE,))
    with (w / "jobs.tsv").open("w") as fh:
        for j in jobs:
            fh.write("\t".join(map(str, j)) + "\n")
    with (w / "smoke.tsv").open("w") as fh:
        for m in (BASE, WF1):
            fh.write("\t".join(map(str, (f"seed0.{smoke[:-6]}", m, "dev", smoke, 2, 0, f"{TAG[m]}-smoke"))) + "\n")
    (w / "hashes.json").write_text(json.dumps(hashes, indent=1) + "\n")
    print(f"{len(jobs)} jobs, {sum(int(j[4]) for j in jobs)} episodes; panels {', '.join(hashes)} match")


if __name__ == "__main__":
    main()
