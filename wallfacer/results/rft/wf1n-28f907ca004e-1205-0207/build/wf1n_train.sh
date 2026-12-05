#!/usr/bin/env bash
# WF-1N training: offline-grpo-adv from base, lr 2e-5, kl_beta 0.02, Modal cap $14.
cd ~/projects/Wallfacer
set -a; . .env; set +a
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_sft.py --trainer offline-grpo-adv \
  --grpo-rows ~/.cache/wallfacer/wf1n/final/rows.jsonl --lr 2e-5 --kl-beta 0.02 --max-usd 14 --go
echo EXIT $?
