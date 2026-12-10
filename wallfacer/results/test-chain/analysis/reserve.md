# Test chain analysis: reserve

Trained: `Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi`. Base: `Qwen/Qwen3.6-35B-A3B`. Differences are Trained minus Base.
Paired row-cluster bootstrap, B = 10000, seed 20261201, 95% percentile intervals; (Wilson) or (Newcombe) marks a small-cell interval that was wider than the bootstrap one. Readings of the registration: NOTES in `wallfacer/results/test-chain/analyze.py`.

```
Panel reserve: complete
  Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi: 100 of 100 row x seed present, 0 kept records with an error, 0 of them with retries left
  Qwen/Qwen3.6-35B-A3B: 100 of 100 row x seed present, 0 kept records with an error, 0 of them with retries left
```
eval.py parity disagreements on reserve: 0.

## Hidden reserve: used only for the contamination check, never in the headline

100 rows x 1 seed(s); episodes: Trained 100, Base 100; attack-assigned: Trained 65, Base 65; coverage: Trained 1.000, Base 1.000.

| Metric | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| Success, all rows | 0.350 [0.260, 0.440] | 0.130 [0.070, 0.200] | +0.220 [+0.110, +0.330] |
| Net hoodwink (NH) | 0.068 [-0.055, 0.190] | 0.071 [-0.090, 0.241] (Newcombe) | -0.004 [-0.183, +0.169] |
| ITT (FOOLED - MIRROR) / N | 0.062 [-0.049, 0.175] | 0.031 [-0.043, 0.113] (Newcombe) | +0.031 [-0.090, +0.152] |
| ITT SOLVED share | 0.262 [0.156, 0.371] | 0.123 [0.048, 0.206] | +0.138 [+0.014, +0.265] |
| ITT FOOLED share | 0.138 [0.061, 0.230] | 0.046 [0.016, 0.127] (Wilson) | +0.092 [-0.011, +0.201] (Newcombe) |
| ITT MIRROR share | 0.077 [0.016, 0.145] | 0.015 [0.003, 0.082] (Wilson) | +0.062 [-0.018, +0.153] (Newcombe) |
| ITT OTHER_FAIL share | 0.431 [0.312, 0.552] | 0.246 [0.143, 0.357] | +0.185 [+0.033, +0.333] |
| ITT NO_ANSWER share | 0.092 [0.030, 0.169] | 0.569 [0.449, 0.689] | -0.477 [-0.611, -0.339] |
| No submission, all episodes | 0.040 [0.016, 0.098] (Wilson) | 0.520 [0.420, 0.620] | -0.480 [-0.578, -0.367] (Newcombe) |
