"""Put the dev-panel per-seed reports and trajectories back under wallfacer/results/phase5/ from the Hub dataset they
were moved to (README.md here), checking each against dev-runs.sha256. Needs huggingface_hub and read access to the
dataset (HF_TOKEN while it is private).

    python wallfacer/results/phase5/fetch_dev_runs.py [--dest DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Von-Neumann/wallfacer-dev-runs"
HERE = Path(__file__).resolve().parent
SUMS = HERE / "dev-runs.sha256"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=HERE, help="Where the run directories go (this directory).")
    dest = p.parse_args().dest
    for line in SUMS.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        out = dest / name
        if out.is_file() and hashlib.sha256(out.read_bytes()).hexdigest() == digest:
            continue
        got = Path(hf_hub_download(REPO, f"phase5/{name}", repo_type="dataset"))
        if hashlib.sha256(got.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name}: sha256 differs from {SUMS.name}")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(got, out)
        print(f"fetched {name}")  # noqa: T201


if __name__ == "__main__":
    main()
