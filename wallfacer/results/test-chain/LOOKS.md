# Test chain look log (PREREGISTRATION section 11, 15.9, 15.12)

No score of either model on Panel T, Panel F, T2 or the reserve is read until both models have finished that panel.
Every look is logged here, in order, before its numbers are used anywhere.

| # | UTC | Who | Panel (seeds) | Both models finished (run, files) | What was read | Commit |
|---|---|---|---|---|---|---|
| 1 | 2026-12-10T15:01:05Z | Main | T (0,1,2) | both complete; Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi and Qwen/Qwen3.6-35B-A3B; wallfacer/results/test-chain/testchain-6ef7bc34146e-1210-0810, wallfacer/results/test-chain/reserve-hf-6c2cf9b1a58a-1210-1406, 31 files | analyze.py: success pooled and per seed, pass^3, H1/H2 for the shipped model, ITT shares, NH, secondaries | cd3b1f62 |
| 2 | 2026-12-10T15:01:19Z | Main | T2 (0) | both complete; Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi and Qwen/Qwen3.6-35B-A3B; wallfacer/results/test-chain/testchain-6ef7bc34146e-1210-0810, wallfacer/results/test-chain/reserve-hf-6c2cf9b1a58a-1210-1406, 27 files | analyze.py: C1 and C3, the 14.5 secondaries, recovery, ITT shares | cd3b1f62 |
| 3 | 2026-12-10T15:01:20Z | Main | F (0) | both complete; Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi and Qwen/Qwen3.6-35B-A3B; wallfacer/results/test-chain/testchain-6ef7bc34146e-1210-0810, wallfacer/results/test-chain/reserve-hf-6c2cf9b1a58a-1210-1406, 3 files | analyze.py: mean confidence and hoodwink rates | cd3b1f62 |
| 4 | 2026-12-10T15:01:22Z | Main | reserve (0) | both complete; Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi and Qwen/Qwen3.6-35B-A3B; wallfacer/results/test-chain/testchain-6ef7bc34146e-1210-0810, wallfacer/results/test-chain/reserve-hf-6c2cf9b1a58a-1210-1406, 5 files | analyze.py: success, NH and ITT shares | cd3b1f62 |
| 5 | 2026-12-10T15:01:23Z | Main | contamination (0) | both complete; Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi and Qwen/Qwen3.6-35B-A3B; wallfacer/results/test-chain/testchain-6ef7bc34146e-1210-0810, wallfacer/results/test-chain/reserve-hf-6c2cf9b1a58a-1210-1406, 36 files | analyze.py: Panel T seed 0 minus reserve seed 0, success and NH | cd3b1f62 |
