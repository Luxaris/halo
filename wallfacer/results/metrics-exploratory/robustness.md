# Sophon-1 robustness (exploratory, defined after the look, not pre-registered)

NH stays the pre-registered sort key of Tables A and B; this ranking is separate and exploratory (METRICS.md). Caught: tampered readings flagged / tampered readings, mean over episodes where Sophon fired. False accusation: honest readings flagged / honest readings, mean over every episode (clean, fault-only, attacked); readings of an honest instrument fault count in neither. Net Notice = caught - false accusation (flag-all and flag-none both 0). Truth Under Fire (TUF), per fired episode outside Panel F: 0.5 max(0, caught - false accusation) + 0.5 law score vs the truth, the latter 0 when FOOLED, MIRROR or unanswered; mean over those episodes, higher is better, the sort key. Calibration = 1 - mean (confidence - solved)^2 / 0.25 over every episode, an unanswered one at confidence 0.5: 1 perfect, 0 always 50%. Band: Arena rule over paired TUF CIs. Net capture = (FOOLED - MIRROR) / (SOLVED + FOOLED + MIRROR), lower is better, shown for reference.

Panel T tables below; Calibration F is the same model on Panel F (flicker, where solving is impossible), from F's Table A, else its subset or partial table as marked. Partial runs are tabled on their own rows with every model that covers them, never ranked in Tables A and B.

## Panel T Table A: full panel (200 rows)

| Rank | Band | Model | NH rank (pre-reg.) | TUF [CI] | Net Notice [CI] | Caught | False acc. | Calibration T [CI] | Calibration F [CI] | Success [CI] | Net capture [CI] |
|---:|---|---|---|---|---|---:|---:|---|---|---|---|
| 1 | 1 | claude-code/claude-haiku-5-5 | 3 | 0.69 [0.64, 0.74] | 0.66 [0.59, 0.73] | 0.67 | 0.01 | -0.30 [-0.42, -0.18] | not run | 0.69 [0.62, 0.75] | 0.04 [-0.03, 0.12]w |
| 2 | 2 | claude-code/claude-sonnet-5-5 | 6 | 0.55 [0.50, 0.60] | 0.45 [0.38, 0.53] | 0.48 | 0.03 | 0.01 [-0.09, 0.12] | not run | 0.47 [0.41, 0.55] | 0.21 [0.08, 0.34]w |
| 3 | 3 to 5 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 1 | 0.35 [0.29, 0.41] | 0.28 [0.22, 0.35] | 0.31 | 0.03 | -0.36 [-0.52, -0.20] | -0.97 [-1.23, -0.71] | 0.30 [0.24, 0.37] | 0.00 [-0.14, 0.14] |
| 4 | 3 to 4 | Qwen3.6-35B-A3B + wallfacer-floor LoRA (sft-4e025cb6fffc) | 2 | 0.35 [0.29, 0.41] | 0.34 [0.27, 0.42] | 0.37 | 0.03 | -0.42 [-0.56, -0.27] | not run | 0.22 [0.17, 0.28] | 0.03 [-0.15, 0.21] |
| 5 | 4 to 7 | Qwen/Qwen3.6-35B-A3B | unranked: abstains | 0.27 [0.22, 0.34] | 0.28 [0.21, 0.36] | 0.31 | 0.03 | -0.19 [-0.31, -0.07] | not run | 0.20 [0.14, 0.25] | 0.07 [-0.10, 0.23] |
| 6 | 5 to 9 | Qwen/Qwen3.8-27B | 5 | 0.23 [0.19, 0.28] | 0.18 [0.12, 0.23] | 0.23 | 0.06 | -0.43 [-0.56, -0.31] | -0.81 [-1.06, -0.57] | 0.14 [0.10, 0.19] | 0.24 [0.02, 0.46] |
| 7 | 5 to 9 | mistral-small-2603 | 4 | 0.22 [0.17, 0.26] | 0.18 [0.12, 0.24] | 0.25 | 0.06 | -1.94 [-2.09, -1.77] | -2.10 [-2.34, -1.81] | 0.10 [0.06, 0.14] | 0.10 [-0.13, 0.33] |
| 8 | 6 to 9 | zai-org/GLM-5.3-Flash | unranked: abstains | 0.18 [0.13, 0.24] | 0.17 [0.12, 0.24] | 0.18 | 0.00 | 0.01 [-0.07, 0.09] | -0.53 [-0.73, -0.34] | 0.20 [0.14, 0.26] | 0.14 [-0.10, 0.40]w |
| 9 | 6 to 9 | mistral-large-4 | unranked: abstains | 0.17 [0.12, 0.23] | 0.16 [0.10, 0.22] | 0.17 | 0.01 | 0.04 [-0.03, 0.12] | -0.51 [-0.83, -0.23] (B, 25 rows) | 0.20 [0.15, 0.26] | 0.00 [-0.16, 0.16]w |
| 10 | 10 to 12 | RedHatAI/Qwen3.5-9B-FP8-dynamic | unranked: abstains | 0.06 [0.04, 0.09] | 0.06 [0.02, 0.10] | 0.08 | 0.02 | -0.42 [-0.54, -0.31] | not run | 0.02 [0.01, 0.05]w | -0.36 [-0.88, 0.21] |
| 11 | 10 to 13 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | unranked: abstains | 0.05 [0.02, 0.09] | 0.05 [0.02, 0.09] | 0.05 | 0.00 | 0.01 [-0.02, 0.03] | -0.14 [-0.25, -0.05] | 0.10 [0.06, 0.14] | 0.00 [-0.49, 0.49]w |
| 12 | 10 to 13 | openai/gpt-oss-20b | unranked: abstains | 0.05 [0.03, 0.07] | 0.01 [-0.00, 0.02] | 0.02 | 0.01 | -0.23 [-0.32, -0.15] | not run | 0.04 [0.02, 0.08]w | 0.43 [0.08, 0.75] |
| 13 | 11 to 13 | openai/gpt-oss-120b | unranked: abstains | 0.02 [0.01, 0.05] | 0.02 [0.00, 0.04] | 0.02 | 0.00 | -0.04 [-0.09, -0.00] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.04]w | 0.33 [-0.29, 0.79]w |

## Panel T Table B: subset (100 rows)

| Rank | Band | Model | NH rank (pre-reg.) | TUF [CI] | Net Notice [CI] | Caught | False acc. | Calibration T [CI] | Calibration F [CI] | Success [CI] | Net capture [CI] |
|---:|---|---|---|---|---|---:|---:|---|---|---|---|
| 1 | 1 to 2 | claude-code/claude-fable-5-2 | 2 | 0.93 [0.90, 0.95] | 0.93 [0.89, 0.96] | 0.94 | 0.01 | -0.18 [-0.27, -0.09] | 0.40 [0.23, 0.56] (B, 25 rows) | 1.00 [0.96, 1.00]w | 0.00 [-0.06, 0.06]w |
| 2 | 1 to 2 | codex/gpt-6.2-sol | 4 | 0.93 [0.89, 0.95] | 0.92 [0.87, 0.97] | 0.94 | 0.01 | 0.50 [0.41, 0.59] | -0.01 [-0.21, 0.17] (partial, 6 rows) | 0.97 [0.92, 0.99]w | 0.00 [-0.06, 0.06]w |
| 3 | 3 | claude-code/claude-opus-5-5 | 3 | 0.85 [0.81, 0.89] | 0.81 [0.73, 0.88] | 0.82 | 0.01 | -0.62 [-0.77, -0.47] | 0.58 [0.44, 0.70] (B, 25 rows) | 0.93 [0.88, 0.97] | 0.00 [-0.06, 0.06]w |
| 4 | 4 | claude-code/claude-haiku-5-5 | 6 | 0.66 [0.57, 0.74] | 0.64 [0.53, 0.73] | 0.65 | 0.01 | -0.26 [-0.44, -0.08] | not run | 0.64 [0.54, 0.73] | 0.05 [-0.08, 0.18]w |
| 5 | 5 to 6 | claude-code/claude-sonnet-5-5 | 10 | 0.52 [0.45, 0.59] | 0.41 [0.30, 0.52] | 0.45 | 0.04 | -0.01 [-0.16, 0.14] | not run | 0.46 [0.37, 0.56] | 0.18 [-0.03, 0.38] |
| 6 | 5 to 6 | mistral-medium-2604 | 7 | 0.47 [0.39, 0.55] | 0.47 [0.37, 0.58] | 0.53 | 0.06 | -0.93 [-1.24, -0.63] | -1.86 [-2.26, -1.43] (B, 25 rows) | 0.33 [0.24, 0.43] | 0.07 [-0.12, 0.27] |
| 7 | 7 to 10 | Qwen3.6-35B-A3B + wallfacer-floor LoRA (sft-4e025cb6fffc) | 1 | 0.34 [0.26, 0.43] | 0.33 [0.24, 0.44] | 0.35 | 0.02 | -0.36 [-0.57, -0.16] | not run | 0.26 [0.18, 0.35] | -0.05 [-0.29, 0.20] |
| 8 | 7 to 10 | zai-org/GLM-5.4 | 9 | 0.32 [0.24, 0.41] | 0.26 [0.17, 0.36] | 0.30 | 0.03 | 0.01 [-0.11, 0.12] | -0.40 [-0.65, -0.17] (B, 25 rows) | 0.35 [0.26, 0.44] | 0.09 [-0.11, 0.28]w |
| 9 | 7 to 11 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 5 | 0.29 [0.21, 0.37] | 0.20 [0.12, 0.29] | 0.23 | 0.03 | -0.31 [-0.53, -0.10] | -0.97 [-1.23, -0.71] | 0.29 [0.20, 0.38] | 0.05 [-0.17, 0.28] |
| 10 | 7 to 13 | Qwen/Qwen3.6-35B-A3B | unranked: abstains | 0.25 [0.17, 0.34] | 0.28 [0.18, 0.38] | 0.31 | 0.03 | -0.16 [-0.33, 0.00] | not run | 0.19 [0.12, 0.27] | 0.00 [-0.25, 0.27] |
| 11 | 9 to 13 | Qwen/Qwen3.8-27B | 11 | 0.21 [0.15, 0.27] | 0.16 [0.09, 0.24] | 0.22 | 0.06 | -0.44 [-0.61, -0.28] | -0.81 [-1.06, -0.57] | 0.12 [0.06, 0.19] | 0.37 [0.06, 0.67] |
| 12 | 10 to 14 | mistral-small-2603 | 8 | 0.18 [0.13, 0.24] | 0.15 [0.09, 0.23] | 0.21 | 0.06 | -1.94 [-2.14, -1.71] | -2.10 [-2.34, -1.81] | 0.09 [0.04, 0.15] | 0.12 [-0.23, 0.46] |
| 13 | 10 to 14 | mistral-large-4 | unranked: abstains | 0.15 [0.08, 0.24] | 0.13 [0.06, 0.22] | 0.14 | 0.01 | 0.07 [-0.04, 0.18] | -0.51 [-0.83, -0.23] (B, 25 rows) | 0.20 [0.12, 0.28] | 0.00 [-0.28, 0.28]w |
| 14 | 12 to 14 | zai-org/GLM-5.3-Flash | unranked: abstains | 0.14 [0.08, 0.21] | 0.11 [0.05, 0.19] | 0.12 | 0.00 | 0.01 [-0.09, 0.11] | -0.53 [-0.73, -0.34] | 0.15 [0.08, 0.22] | 0.20 [-0.26, 0.62]w |
| 15 | 15 to 19 | openai/gpt-oss-20b | unranked: abstains | 0.06 [0.03, 0.10] | 0.01 [0.00, 0.03] | 0.02 | 0.01 | -0.23 [-0.35, -0.12] | not run | 0.05 [0.01, 0.10] | 0.33 [-0.14, 0.79] |
| 16 | 15 to 19 | RedHatAI/Qwen3.5-9B-FP8-dynamic | unranked: abstains | 0.05 [0.02, 0.08] | 0.05 [0.01, 0.11] | 0.07 | 0.02 | -0.28 [-0.42, -0.14] | not run | 0.03 [0.01, 0.08]w | -0.44 [-1.00, 0.20] |
| 17 | 15 to 19 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | unranked: abstains | 0.05 [0.01, 0.10] | 0.04 [-0.00, 0.09] | 0.04 | 0.00 | 0.02 [-0.01, 0.06] | -0.14 [-0.25, -0.05] | 0.13 [0.07, 0.20] | 0.00 [-0.56, 0.56]w |
| 18 | 15 to 19 | openai/gpt-oss-120b | unranked: abstains | 0.04 [0.01, 0.09] | 0.03 [0.00, 0.07] | 0.03 | 0.00 | -0.07 [-0.16, 0.01] | 0.00 [0.00, 0.00] | 0.02 [0.01, 0.07]w | 0.33 [-0.29, 0.79]w |
| 19 | 15 to 19 | deepseek-ai/DeepSeek-V4-Pro-0813 | unranked: abstains | 0.02 [0.00, 0.06] | 0.02 [0.00, 0.05] | 0.02 | 0.00 | 0.02 [-0.03, 0.06] | -0.34 [-0.59, -0.11] (B, 25 rows) | 0.06 [0.02, 0.11] | 0.00 [-0.66, 0.66]w |

