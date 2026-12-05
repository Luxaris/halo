#!/usr/bin/env bash
# WF-1N dev: 2 seeds x 100 rows on Modal, cap $4.
cd ~/projects/Wallfacer
set -a; . .env; set +a
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py --model lora \
  --adapter-dir ~/.cache/wallfacer/rft-sft/wgrpo-28f907ca004e-1205-0207/adapter --split dev --seeds 2 --limit 100 --max-usd 4 ${GO:-}
echo EXIT $?
