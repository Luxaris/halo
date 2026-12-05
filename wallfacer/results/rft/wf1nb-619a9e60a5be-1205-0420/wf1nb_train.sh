#!/usr/bin/env bash
# WF-1N-b training: WF-1N rows, warm start from WF-1, lr 1e-5, kl_beta 0.02. Expected ~$7.2, hard bound $10.2.
cd ~/.cache/wallfacer/wf1n/wt
set -a; . ./.env; set +a
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_sft.py --trainer offline-grpo-adv \
  --grpo-rows ~/.cache/wallfacer/wf1n/final/rows.jsonl --lr 1e-5 --kl-beta 0.02 \
  --init-adapter ~/.cache/wallfacer/rft-sft/wgrpo-f678a15eb057-1204-2017/adapter --max-usd 10.2 --go
echo EXIT $?
