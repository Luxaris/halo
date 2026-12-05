#!/usr/bin/env bash
# WF-1N full version: WF-1 rollouts, 60 fresh train rows x 8 (80% Sophon), Modal, cap $8.
cd /home/user/.cache/wallfacer/wf1n/wt
set -a; . ~/projects/Wallfacer/.env; set +a
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py --stage-a --model lora \
  --adapter-dir ~/.cache/wallfacer/rft-sft/wgrpo-f678a15eb057-1204-2017/adapter \
  --rows-file wallfacer/results/rft/wf1n-train60.jsonl:8 --max-usd 8 --go
echo EXIT $?
