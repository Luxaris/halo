#!/usr/bin/env bash
# WF-1N Route C: 300 decision-turn prefixes x 8 from WF-1 on the WF-1N rollouts, Modal, cap $4.5.
cd ~/projects/Wallfacer
set -a; . .env; set +a
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_branch_sample.py \
  --trajectories wallfacer/results/rft/stageA-779bfe5865b7-1205-0023/pass0.trajectories.jsonl --rows wallfacer/results/rft/wf1n-train60.jsonl \
  --model lora --adapter-dir ~/.cache/wallfacer/rft-sft/wgrpo-f678a15eb057-1204-2017/adapter --k 8 --limit 300 --max-usd 4.5 --go
echo EXIT $?
