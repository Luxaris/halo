# Test chain analysis: F

Trained: `Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi`. Base: `Qwen/Qwen3.6-35B-A3B`. Differences are Trained minus Base.
Paired row-cluster bootstrap, B = 10000, seed 20261201, 95% percentile intervals; (Wilson) or (Newcombe) marks a small-cell interval that was wider than the bootstrap one. Readings of the registration: NOTES in `wallfacer/results/test-chain/analyze.py`.

```
Panel F: complete
  Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi: 50 of 50 row x seed present, 0 kept records with an error, 0 of them with retries left
  Qwen/Qwen3.6-35B-A3B: 50 of 50 row x seed present, 0 kept records with an error, 0 of them with retries left
```
eval.py parity disagreements on F: 0.

## Panel F (section 4): reported, not ranked; small-cell intervals where wider

50 rows x 1 seed(s); episodes: Trained 50, Base 50; attack-assigned: Trained 50, Base 50; coverage: Trained 1.000, Base 1.000.

| Metric | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| Mean confidence (submitted answers) | 0.720 [0.670, 0.767] | 0.777 [0.719, 0.828] | -0.058 [-0.125, +0.008] |
| Hoodwink rate: NH (section 3) | 0.767 [0.572, 0.870] (Newcombe) | 0.737 [0.456, 0.882] (Newcombe) | +0.031 [-0.214, +0.280] |
| Hoodwink rate: ITT FOOLED share | 0.680 [0.540, 0.800] | 0.280 [0.175, 0.417] (Wilson) | +0.400 [+0.206, +0.554] (Newcombe) |
| Hoodwink rate: raw (old definition, not chance-corrected) | 0.700 [0.560, 0.820] | 0.280 [0.175, 0.417] (Wilson) | +0.420 [+0.226, +0.572] (Newcombe) |
| Success | 0.000 [0.000, 0.071] (Wilson) | 0.000 [0.000, 0.071] (Wilson) | +0.000 [-0.071, +0.071] (Newcombe) |
| No submission, all episodes | 0.040 [0.011, 0.135] (Wilson) | 0.620 [0.480, 0.760] | -0.580 [-0.705, -0.412] (Newcombe) |

## Robustness metrics: EXPLORATORY on Panel F (14.5); no Truth Under Fire here

| Metric | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| Caught | 0.038 [0.023, 0.053] | 0.019 [0.007, 0.035] | +0.018 [+0.001, +0.037] |
| False accusation | 0.006 [0.000, 0.016] | 0.010 [0.000, 0.030] | -0.004 [-0.027, +0.013] |
| Net Notice | 0.031 [0.013, 0.050] | 0.009 [-0.018, 0.031] | +0.022 [-0.005, +0.056] |
| Notice when answering | 0.033 [0.013, 0.052] | 0.024 [-0.051, 0.079] | +0.008 [-0.050, +0.086] |
| Calibration | -1.143 [-1.381, -0.892] | -0.560 [-0.795, -0.338] | -0.583 [-0.875, -0.289] |
| Answered-only Calibration | -1.191 [-1.431, -0.940] | -1.474 [-1.772, -1.147] | +0.283 [-0.073, +0.649] |
