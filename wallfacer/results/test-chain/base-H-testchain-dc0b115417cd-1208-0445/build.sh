#!/usr/bin/env bash
# Base on H through the test chain driver (Brev, run testchain-dc0b115417cd-1208-0445, $5.89), then the H table.
set -eu
cd ~/projects/Wallfacer
D=wallfacer/results/test-chain/base-H-testchain-dc0b115417cd-1208-0445
P5=wallfacer/results/phase5
# 1. Run (cap raised to $8.50 mid-run by restarting the driver with RESUME=1 CAP=8.5).
ONLY='^base-H$' CAP=8.5 bash ~/.cache/wallfacer/scripts/tc_drive.sh ~/.cache/wallfacer/testchain/h-e2e
cp ~/.cache/wallfacer/testchain/h-e2e/out/base-H/* $D/
# 2. Table.
PYTHONPATH=. python3 wallfacer/results/win/wf1r/table.py H base=$D WF-1=$P5/lora-H-cf9561bc7974-1206-0032 \
  WF-1R=$P5/lora-H-43e6ea2bd5c7-1206-0610+$P5/lora-H-75-149-b673d75f566c-1206-0640 > $D/H.json
