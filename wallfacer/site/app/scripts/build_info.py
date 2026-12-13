"""Write src/data/build.json, the two facts about a build that are not in the main repo's result files.

    python scripts/build_info.py <main repo>

- public_sha: the id, in the public repository, of the main-repo commit the data was synced from. The public
  repository has rewritten commit ids; wallfacer/SHA_MAP.tsv in a public checkout maps old to new. SHA_MAP (a path) or
  the first existing default below is read. No map or no entry for this commit: null, and the page prints no id.
- trajectories: null, because the trajectories dataset is not published. WITH_TRAJECTORIES=1 puts the link to it and
  the sentence about it back on the page.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

AUDIT = Path.home() / ".cache/wallfacer/audit"
MAPS = [AUDIT / d / "repo/wallfacer/SHA_MAP.tsv" for d in ("public-final", "public-push1")]


def public_sha(repo: Path) -> str | None:
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    explicit = os.environ.get("SHA_MAP")
    for path in [Path(explicit)] if explicit else MAPS:
        if path.exists():
            with path.open(newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    if row["old_sha"] == head.stdout.strip():
                        return row["new_sha"]
    return None


TRAJECTORIES = {
    "label": "Agent trajectories dataset",
    "url": "https://huggingface.co/datasets/Von-Neumann/wallfacer-trajectories",
    "note": "Test trajectories are published as a dataset, apart from this page.",
}


def main() -> int:
    trajectories = TRAJECTORIES if os.environ.get("WITH_TRAJECTORIES") == "1" else None
    info = {"public_sha": public_sha(Path(sys.argv[1])), "trajectories": trajectories}
    out = Path(__file__).resolve().parent.parent / "src/data/build.json"
    out.write_text(json.dumps(info, indent=1) + "\n")
    print(f"build.json: {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
