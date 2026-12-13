"""Upload the built static site, with the plain report as report.html, to a Hugging Face static Space. The Space's
README.md is kept and its visibility is never changed. A public Space is only updated with SPACE_IS_PUBLISHED=1.

    HF_TOKEN=... python scripts/upload_space.py dist-static Von-Neumann/wallfacer-writeup
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi


def main() -> int:
    folder, space = Path(sys.argv[1]), sys.argv[2]
    if not all((folder / n).exists() for n in ("index.html", "attacks.html", "report.html")):
        raise SystemExit("the folder must hold index.html, attacks.html and report.html")
    if (folder / "README.md").exists():
        raise SystemExit("the folder must not hold README.md: the Space keeps its own")
    api = HfApi()
    info = api.space_info(space)
    if not info.private and os.environ.get("SPACE_IS_PUBLISHED") != "1":
        raise SystemExit(f"{space} is not private: stopping, nothing uploaded (set SPACE_IS_PUBLISHED=1 to update it)")
    commit = api.upload_folder(
        folder_path=str(folder),
        repo_id=space,
        repo_type="space",
        commit_message="Designed writeup as index.html, plain report as report.html",
        delete_patterns=["assets/*"],  # old hashed bundles
    )
    after = api.space_info(space)
    print(f"uploaded to {space}: {commit.oid}; private: {after.private}; files: {len(after.siblings)}")
    return 0 if after.private == info.private else 1


if __name__ == "__main__":
    sys.exit(main())
