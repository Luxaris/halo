"""Build the training dataset the Qwen3.6 configs read, inside the job, from the staged jsonl files.

    python wallfacer/launch/prepare_data.py --src /outputs/stage/<rev>/data --out /wfdata/wallfacer-env

Halo reads a local .jsonl as one split (it would then cut a placeholder test split), and a local directory only as a
``save_to_disk`` dataset (halo/data/sources/loading.py, load_dataset_from_source). So this writes a DatasetDict with
"train" from train.jsonl and "test" from dev.jsonl (the in-training eval) to --out, which is the path the configs'
``dataset`` entry names. Both files must match wallfacer/data/SHA256SUMS; test.jsonl is never read. ``--train-rows``
(a wallfacer/rft/grpo_mix.py list) keeps only those train rows, in its order. ``--train-file`` replaces train.jsonl
with a file of fresh generated rows (an amendment's row range, not in SHA256SUMS): every row must carry split "train"
and its sha256 must equal ``--train-sha256``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
    p.add_argument("--train-rows", type=Path, help="grpo_mix.py JSON: the train rows to keep, in order.")
    p.add_argument("--train-file", type=Path, help="Fresh train-split rows to train on instead of train.jsonl.")
    p.add_argument("--train-sha256", help="The --train-file's expected sha256 (required with it).")
    args = p.parse_args()
    if (args.train_file is None) != (args.train_sha256 is None):
        raise SystemExit("--train-file and --train-sha256 go together")
    if args.train_file is not None and args.train_rows is not None:
        raise SystemExit("--train-rows indexes train.jsonl; it does not combine with --train-file")
    src = Path(args.src)
    sums = {name: digest for digest, name in (line.split() for line in SUMS.read_text().splitlines() if line.strip())}
    files = {split: src / name for split, name in SPLITS.items()}
    expected = {split: sums.get(name) for split, name in SPLITS.items()}
    if args.train_file is not None:
        files["train"], expected["train"] = args.train_file, args.train_sha256
    for split, path in files.items():
        got = _sha256(path)
        if expected[split] != got:
            raise SystemExit(f"{path}: sha256 {got} does not match the expected {expected[split]}")
    # One file per split: dev rows carry audit columns (canary, baseline_*) that train rows lack, so one json builder
    # over both files fails its schema cast.
    ds = DatasetDict({split: Dataset.from_json(str(path)) for split, path in files.items()})
    if args.train_file is not None:
        splits = set(ds["train"]["split"])
        if splits != {"train"}:
            raise SystemExit(f"{args.train_file}: split fields {sorted(splits)}, train only allowed")
    if args.train_rows is not None:
        mix = json.loads(args.train_rows.read_text())
        if mix["train_sha256"] != sums["train.jsonl"]:
            raise SystemExit(f"{args.train_rows} was drawn from another train.jsonl ({mix['train_sha256']})")
        ds["train"] = ds["train"].select(mix["rows"])
    ds.save_to_disk(args.out)
    print(f"wrote {args.out}: " + ", ".join(f"{k}={len(v)}" for k, v in ds.items()))  # noqa: T201


if __name__ == "__main__":
    main()
