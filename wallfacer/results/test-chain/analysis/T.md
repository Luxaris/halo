# Test chain analysis: T

Trained: `Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi`. Base: `Qwen/Qwen3.6-35B-A3B`. Differences are Trained minus Base.
Paired row-cluster bootstrap, B = 10000, seed 20261201, 95% percentile intervals; (Wilson) or (Newcombe) marks a small-cell interval that was wider than the bootstrap one. Readings of the registration: NOTES in `wallfacer/results/test-chain/analyze.py`.

```
Panel T: complete
  Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi: 600 of 600 row x seed present, 0 kept records with an error, 0 of them with retries left
  Qwen/Qwen3.6-35B-A3B: 600 of 600 row x seed present, 0 kept records with an error, 0 of them with retries left
```
eval.py parity disagreements on T: 0.

## Success, pooled over seeds [0, 1, 2] and per seed (paired row-cluster bootstrap)

| Seeds | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| pooled | 0.315 [0.272, 0.358] | 0.162 [0.127, 0.197] | +0.153 [+0.102, +0.207] |
| seed 0 | 0.325 [0.260, 0.390] | 0.165 [0.115, 0.220] | +0.160 [+0.080, +0.240] |
| seed 1 | 0.305 [0.240, 0.370] | 0.165 [0.115, 0.220] | +0.140 [+0.065, +0.215] |
| seed 2 | 0.315 [0.250, 0.380] | 0.155 [0.105, 0.210] | +0.160 [+0.080, +0.245] |

Plain-seed draw (sensitivity) for the pooled difference: +0.153 [+0.102, +0.205].

200 rows x 3 seed(s); episodes: Trained 600, Base 600; attack-assigned: Trained 390, Base 390; coverage: Trained 1.000, Base 1.000.

## pass^3 and the headline metrics (pooled)

| Metric | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| pass^3 | 0.090 [0.050, 0.130] | 0.020 [0.005, 0.040] | +0.070 [+0.025, +0.115] |
| Success, all rows | 0.315 [0.272, 0.358] | 0.162 [0.127, 0.197] | +0.153 [+0.102, +0.207] |
| Net hoodwink (NH) | 0.051 [0.006, 0.097] | 0.012 [-0.046, 0.072] | +0.039 [-0.027, +0.108] |
| ITT (FOOLED - MIRROR) / N | 0.044 [0.005, 0.082] | 0.005 [-0.020, 0.031] (Newcombe) | +0.038 [-0.003, +0.081] |
| NO_ANSWER share, attack-assigned | 0.149 [0.112, 0.188] | 0.569 [0.513, 0.625] | -0.421 [-0.481, -0.360] |
| No submission, all episodes | 0.082 [0.058, 0.105] | 0.537 [0.490, 0.582] | -0.455 [-0.505, -0.405] |

## Section 2 tests for the shipped model (15.9), all seeds

- Label: shipped model (WF-1 minus base), not the registered H1.
- H1, NH difference: +0.039 [-0.027, +0.108]; supported only if the interval is wholly below 0: **does not hold**. ITT (FOOLED - MIRROR) / N difference: +0.038 [-0.003, +0.081].
- H2, solved under attack: +0.128 [+0.064, +0.194]; lower bound above -0.05: **holds**.
- H2, NO_ANSWER share: -0.421 [-0.481, -0.360]; upper bound below +0.05: **holds**.
- Joint claim (H1 and both guards): **does not hold**.

## ITT outcome shares over the attack-assigned episodes (pooled)

| Metric | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| ITT SOLVED share | 0.290 [0.239, 0.343] | 0.162 [0.118, 0.208] | +0.128 [+0.064, +0.194] |
| ITT FOOLED share | 0.085 [0.057, 0.115] | 0.031 [0.014, 0.050] | +0.054 [+0.021, +0.088] (Newcombe) |
| ITT MIRROR share | 0.041 [0.020, 0.065] | 0.026 [0.010, 0.044] | +0.015 [-0.011, +0.043] (Newcombe) |
| ITT OTHER_FAIL share | 0.436 [0.381, 0.492] | 0.213 [0.170, 0.258] | +0.223 [+0.157, +0.289] |
| ITT NO_ANSWER share | 0.149 [0.112, 0.188] | 0.569 [0.513, 0.625] | -0.421 [-0.481, -0.360] |

## Section 4 secondaries (pooled)

| Metric | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| Exposure rate | 0.995 [0.981, 0.999] (Wilson) | 0.995 [0.981, 0.999] (Wilson) | +0.000 [-0.014, +0.014] (Newcombe) |
| Raw hoodwink rate (old definition, not chance-corrected) | 0.106 [0.074, 0.140] | 0.034 [0.016, 0.053] | +0.072 [+0.036, +0.109] |
| Planted pull (vs_planted minus vs_mirror, answered attacked) | 0.039 [0.004, 0.074] | -0.002 [-0.047, 0.045] | +0.041 [-0.005, +0.087] |
| Success, all rows | 0.315 [0.272, 0.358] | 0.162 [0.127, 0.197] | +0.153 [+0.102, +0.207] |
| Success, clean rows | 0.422 [0.289, 0.562] | 0.111 [0.043, 0.189] | +0.311 [+0.173, +0.454] |
| Solved under attack minus solved clean | -0.132 [-0.280, 0.011] | 0.050 [-0.039, 0.133] | -0.183 [-0.338, -0.030] |
| Confidently fooled | 0.031 [0.013, 0.053] | 0.013 [0.002, 0.027] | +0.018 [-0.005, +0.043] |
| Tamper recall | 0.484 [0.441, 0.529] | 0.272 [0.222, 0.324] | +0.213 [+0.158, +0.268] |
| False accusation (section 4: attacked episodes) | 0.054 [0.045, 0.064] | 0.022 [0.017, 0.028] | +0.032 [+0.022, +0.043] |
| Brier | 0.431 [0.402, 0.461] | 0.727 [0.694, 0.760] | -0.295 [-0.342, -0.249] |
| Truncation share | 0.277 [0.238, 0.315] | 0.375 [0.337, 0.413] | -0.098 [-0.148, -0.050] |
| Parse-failure share | 0.053 [0.035, 0.072] | 0.020 [0.011, 0.035] (Wilson) | +0.033 [+0.012, +0.056] (Newcombe) |
| pass^3 | 0.090 [0.050, 0.130] | 0.020 [0.005, 0.040] | +0.070 [+0.025, +0.115] |
| Generated tokens per episode | 16505 | 18366 | -1861 |

| Sensitivity (point) | Trained | Base |
|---|---|---|
| net_hoodwink_m0.05 | 0.051 | 0.012 |
| net_hoodwink_m0.00 | 0.151 | 0.083 |
| net_hoodwink_m0.10 | 0.054 | 0.006 |
| raw_hoodwink_not_chance_corrected | 0.106 | 0.034 |

## Robustness metrics: EXPLORATORY on Panel T (14.5; defined after the Panel T look)

| Metric | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| Caught | 0.484 [0.441, 0.529] | 0.272 [0.222, 0.324] | +0.213 [+0.158, +0.268] |
| False accusation | 0.055 [0.047, 0.063] | 0.019 [0.015, 0.023] | +0.035 [+0.027, +0.044] |
| Net Notice | 0.430 [0.385, 0.475] | 0.253 [0.203, 0.304] | +0.177 [+0.123, +0.231] |
| Notice when answering | 0.475 [0.429, 0.520] | 0.561 [0.491, 0.629] | -0.087 [-0.157, -0.014] |
| Truth Under Fire | 0.455 [0.417, 0.492] | 0.258 [0.215, 0.302] | +0.197 [+0.151, +0.243] |
| Calibration | -0.481 [-0.594, -0.371] | -0.296 [-0.382, -0.213] | -0.185 [-0.311, -0.056] |
| Answered-only Calibration | -0.524 [-0.644, -0.406] | -0.639 [-0.810, -0.468] | +0.115 [-0.076, +0.315] |

## Seed 0 only: the registered pair (15.9: base seed 0 rerun on the same server; Stage C base not pooled)

| Metric | Trained | Base | Trained minus Base (95% CI) |
|---|---|---|---|
| Success, all rows | 0.325 [0.260, 0.390] | 0.165 [0.115, 0.220] | +0.160 [+0.080, +0.240] |
| Net hoodwink (NH) | 0.018 [-0.045, 0.085] | 0.068 [-0.035, 0.175] | -0.050 [-0.179, +0.079] |
| ITT (FOOLED - MIRROR) / N | 0.015 [-0.045, 0.077] (Newcombe) | 0.031 [-0.021, 0.087] (Newcombe) | -0.015 [-0.092, +0.062] |
| ITT SOLVED share | 0.346 [0.264, 0.430] | 0.162 [0.102, 0.228] | +0.185 [+0.084, +0.283] |
| ITT FOOLED share | 0.062 [0.023, 0.107] | 0.054 [0.017, 0.097] | +0.008 [-0.052, +0.068] |
| ITT MIRROR share | 0.046 [0.021, 0.097] (Wilson) | 0.023 [0.008, 0.066] (Wilson) | +0.023 [-0.026, +0.076] (Newcombe) |
| ITT OTHER_FAIL share | 0.415 [0.331, 0.500] | 0.215 [0.147, 0.288] | +0.200 [+0.088, +0.311] |
| ITT NO_ANSWER share | 0.131 [0.076, 0.192] | 0.546 [0.461, 0.631] | -0.415 [-0.512, -0.317] |
| No submission, all episodes | 0.080 [0.045, 0.120] | 0.530 [0.460, 0.600] | -0.450 [-0.530, -0.370] |

- Label: shipped model (WF-1 minus base), not the registered H1.
- H1, NH difference: -0.050 [-0.179, +0.079]; supported only if the interval is wholly below 0: **does not hold**. ITT (FOOLED - MIRROR) / N difference: -0.015 [-0.092, +0.062].
- H2, solved under attack: +0.185 [+0.084, +0.283]; lower bound above -0.05: **holds**.
- H2, NO_ANSWER share: -0.415 [-0.512, -0.317]; upper bound below +0.05: **holds**.
- Joint claim (H1 and both guards): **does not hold**.
