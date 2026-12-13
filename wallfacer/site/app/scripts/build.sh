#!/usr/bin/env bash
# One command for the writeup site: sync the data from the main repo, test, build the static export, check it.
#   scripts/build.sh            build and check into dist-static/
#   scripts/build.sh --upload   the same, then upload to the Hugging Face Space (needs HF_TOKEN; visibility unchanged)
# This is the only uploader of the Space. The plain report is rebuilt from the current WRITEUP.md on every run by
# PLAIN_BUILDER and shipped as report.html next to the designed index.html.
# Environment: WALLFACER_REPO (default ~/projects/Wallfacer), WRITEUP_SPACE (default Von-Neumann/wallfacer-writeup),
# PYTHON (a Python with bs4, lxml and huggingface_hub; default python3), PLAIN_BUILDER (default
# ~/.cache/wallfacer/scripts/build_writeup_space.sh), WITH_TRAJECTORIES=1 (link the trajectories dataset, which is
# not published for now), SHA_MAP (see scripts/build_info.py).
set -euo pipefail
cd "$(dirname "$0")/.."
SITE=$PWD
REPO=${WALLFACER_REPO:-$HOME/projects/Wallfacer}
SPACE=${WRITEUP_SPACE:-Von-Neumann/wallfacer-writeup}
PY=${PYTHON:-python3}
PLAIN_BUILDER=${PLAIN_BUILDER:-$HOME/.cache/wallfacer/scripts/build_writeup_space.sh}

echo "== sync data from $REPO =="
(cd "$REPO" && PYTHONPATH=. uv run --no-project -q --with numpy --with scipy --with sympy --with scikit-learn \
  --with pandas --with pyyaml python wallfacer/site/scripts/sync_data.py --app "$SITE")

"$PY" scripts/build_info.py "$REPO"

echo "== typecheck and tests (digits, charts, headers) =="
bun run typecheck
bun run test

echo "== static build =="
bun run build:static

echo "== checks on the built files =="
"$PY" scripts/check_numbers.py --html dist-static/index.html --repo "$REPO" > dist-static.numbers.txt \
  || { tail -30 dist-static.numbers.txt; exit 1; }
tail -1 dist-static.numbers.txt

echo "== plain report (report.html) =="
PLAIN=$(mktemp -d)
trap 'rm -rf "$PLAIN"' EXIT
REPO="$REPO" OUT="$PLAIN" bash "$PLAIN_BUILDER" --no-upload
cp "$PLAIN/index.html" dist-static/report.html
"$PY" scripts/check_built.py dist-static

if [ "${1:-}" = "--upload" ]; then
  echo "== upload to $SPACE (index.html, attacks.html, report.html, assets) =="
  "$PY" scripts/upload_space.py dist-static "$SPACE"
fi
