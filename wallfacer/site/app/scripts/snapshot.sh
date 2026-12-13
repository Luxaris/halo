#!/usr/bin/env bash
# Copy the tracked source of this site into the main repo as wallfacer/site/app/ (no node_modules, no build output,
# no file over 10 MB). build.sh never writes into the main repo; this is the only script that does.
#   scripts/snapshot.sh
# The copy's src/data/build.json is reset (no commit id, no trajectories link), so the snapshot does not change when
# a later build finds the public commit id.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=${WALLFACER_REPO:-$HOME/projects/Wallfacer}/wallfacer/site/app
rm -rf "$DEST"
mkdir -p "$DEST"
git ls-files -z | rsync -a --from0 --files-from=- --max-size=10m ./ "$DEST/"
printf '{\n "public_sha": null,\n "trajectories": null\n}\n' > "$DEST/src/data/build.json"
echo "snapshot: $(find "$DEST" -type f | wc -l) files in $DEST"
