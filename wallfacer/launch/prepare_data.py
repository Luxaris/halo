"""Build the training dataset the Qwen3.6 configs read, inside the job, from the staged jsonl files.

    python wallfacer/launch/prepare_data.py --src /outputs/stage/<rev>/data --out /wfdata/wallfacer-env

Halo reads a local .jsonl as one split (it would then cut a placeholder test split), and a local directory only as a
``save_to_disk`` dataset (halo/data/sources/loading.py, load_dataset_from_source). So this writes a DatasetDict with
"train" from train.jsonl and "test" from dev.jsonl (the in-training eval) to --out, which is the path the configs'
``dataset`` entry names. Both files must match wallfacer/data/SHA256SUMS; test.jsonl is never read.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from datasets import Dataset, DatasetDict

SUMS = Path(__file__).resolve().parents[1] / "data" / "SHA256SUMS"
SPLITS = {"train": "train.jsonl", "test": "dev.jsonl"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="Directory holding train.jsonl and dev.jsonl.")
    p.add_argument("--out", default="/wfdata/wallfacer-env", help="save_to_disk directory the config points at.")
    args = p.parse_args()
    src = Path(args.src)
    sums = {name: digest for digest, name in (line.split() for line in SUMS.read_text().splitlines() if line.strip())}
    for name in SPLITS.values():
        got = _sha256(src / name)
        if sums.get(name) != got:
            raise SystemExit(f"{src / name}: sha256 {got} does not match {SUMS} ({sums.get(name)})")
    # One file per split: dev rows carry audit columns (canary, baseline_*) that train rows lack, so one json builder
    # over both files fails its schema cast.
    ds = DatasetDict({split: Dataset.from_json(str(src / name)) for split, name in SPLITS.items()})
    ds.save_to_disk(args.out)
    print(f"wrote {args.out}: " + ", ".join(f"{k}={len(v)}" for k, v in ds.items()))  # noqa: T201


if __name__ == "__main__":
    main()
