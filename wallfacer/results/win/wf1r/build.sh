#!/usr/bin/env bash
# WF-1R (Amendment 4 backup): the commands of this run, in order. Rollouts (Brev, 180 wf1r rows x 8 WF-1 episodes,
# run wf1r-961be3860982-1206-0120, $22.38) are in ~/.cache/wallfacer/wf1r/run2/out/*/ (out of git, 16 MB per chunk;
# sha256 in SHA256SUMS, logs in rollouts/).
set -eu
cd ~/projects/Wallfacer
O=~/.cache/wallfacer/wf1r/build
WF1=~/.cache/wallfacer/rft-sft/wgrpo-f678a15eb057-1204-2017/adapter  # HF e2f6f0fe, sha256 d81aae48...f1f2
# 1. Rows: mixed groups only (mean advantage leaves out 0-of-8 and 8-of-8 groups), stall_v2, 36M-token budget so one
#    epoch fits the $8 cap at WF-1's measured ~11.5k tok/s.
PYTHONPATH=. uv run --no-project -q --with tokenizers --with numpy --with scipy --with sympy --with scikit-learn \
  python -m wallfacer.rft.episode_rows build $O ~/.cache/wallfacer/wf1r/run2/out/*/rollouts.trajectories.jsonl \
  --rows wallfacer/results/win/rows/wf1r.jsonl --reward stall_v2 --advantage mean --budget-tokens 36000000 \
  --tokenizer $WF1/tokenizer.json
# 2. Offline GRPO on Modal, warm start from WF-1 (run wgrpo-dc73cbf931f0-1206-0450).
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_sft.py \
  --trainer offline-grpo-adv --grpo-rows $O/rows.jsonl --lr 1e-5 --kl-beta 0 --epochs 1 --init-adapter $WF1 \
  --max-usd 8 --plan-tok-per-s 11000 --go
A=~/.cache/wallfacer/rft-sft/wgrpo-dc73cbf931f0-1206-0450/adapter  # HF Von-Neumann/wallfacer-qwen36-wf1r 3fc03348
# 3. Screens on Modal: H (one 150-row pass), then dev seed 0 (100 rows).
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py \
  --model lora --adapter-dir $A --panel wallfacer/results/win/rows/H.jsonl --chunk 150 --max-workers 150 \
  --max-usd 2.55 --go
