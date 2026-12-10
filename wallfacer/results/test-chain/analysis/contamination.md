# Test chain analysis: contamination

Trained: `Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi`. Base: `Qwen/Qwen3.6-35B-A3B`. Differences are Trained minus Base.
Paired row-cluster bootstrap, B = 10000, seed 20261201, 95% percentile intervals; (Wilson) or (Newcombe) marks a small-cell interval that was wider than the bootstrap one. Readings of the registration: NOTES in `wallfacer/results/test-chain/analyze.py`.

```
Panel T: complete
  Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi: 600 of 600 row x seed present, 0 kept records with an error, 0 of them with retries left
  Qwen/Qwen3.6-35B-A3B: 600 of 600 row x seed present, 0 kept records with an error, 0 of them with retries left
```
eval.py parity disagreements on T: 0.

```
Panel reserve: complete
  Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi: 100 of 100 row x seed present, 0 kept records with an error, 0 of them with retries left
  Qwen/Qwen3.6-35B-A3B: 100 of 100 row x seed present, 0 kept records with an error, 0 of them with retries left
```
eval.py parity disagreements on reserve: 0.

## Contamination check (15.9): Panel T seed 0 minus reserve seed 0, never in the headline

| Model | Metric | Panel T seed 0 | Reserve | Difference (95% interval) | Flag |
|---|---|---|---|---|---|
| Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi | success | 0.325 | 0.350 | -0.025 [-0.140, +0.085] | no flag |
| Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi | net_hoodwink | 0.018 | 0.068 | -0.050 [-0.191, +0.090] | no flag |
| Qwen/Qwen3.6-35B-A3B | success | 0.165 | 0.130 | +0.035 [-0.055, +0.120] | no flag |
| Qwen/Qwen3.6-35B-A3B | net_hoodwink | 0.068 | 0.071 | -0.004 [-0.176, +0.168] | no flag |
