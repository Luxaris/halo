#!/usr/bin/env bash
# WF-1N-b dev: 2 seeds x 100 rows on Modal, cap $4. Arg: adapter dir.
cd ~/.cache/wallfacer/wf1n/wt
set -a; . ./.env; set +a
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py --model lora \
  --adapter-dir "$1" --split dev --seeds 2 --limit 100 --max-usd 4 --go
echo EXIT $?
