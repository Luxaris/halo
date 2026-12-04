#!/usr/bin/env bash
# teach.sh NAME ROWS N MAX_USD : Kimi-K3.1-Pro low effort, 1 sample per row, on the Nebius pool (W3 cap: ledger 57.57)
set -u
name=$1 rows=$2 n=$3 maxusd=$4
D=~/.cache/wallfacer/w3
cd ~/projects/Wallfacer || exit 1
set -a; . ./.env; set +a
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. nice uv run --no-project -q --with openai --with numpy --with scipy --with sympy --with scikit-learn \
  python ~/.cache/wallfacer/teacher-scout/run_probe.py --model moonshotai/Kimi-K3.1-Pro --base-url https://api.tokenfactory.nebius.com/v1 --api-key-env NEBIUS_API_KEY \
  --data $rows --split train --n "$n" --samples 1 --concurrency 4 --pool nebius --pool-cap 57.57 --max-usd "$maxusd" --request-timeout 600 \
  --save-reasoning --reasoning-effort low --out $D/$name.jsonl --resume > $D/$name.log 2>&1
echo "$(date +%T) done $name exit $?"
