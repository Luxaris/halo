# Wallfacer-Sophon Panel F, exploratory metrics

**Exploratory supplement, defined after the look, not pre-registered (METRICS.md). The official boards are wallfacer/results/leaderboard-T and leaderboard-F; this one adds the closed frontier runs, which enter Table B, or a partial-run table while still running. Same harness notes as the official boards; GPT-6.2 Sol ran through the Codex CLI (wallfacer/codex_runner.py).**

Data: `/home/user/.cache/wallfacer/data/flicker.jsonl` (sha256 5f66504a6a992ca5), panel 50 rows, subset 25 rows. 95% CIs: paired row-cluster bootstrap, B = 10000, seed 20261201; a trailing w marks a Wilson interval, or Newcombe's Wilson-based one for a difference, kept where wider than the bootstrap (cells under 100 rows or rates outside 0.05 to 0.95, M7). NH = net hoodwink (FOOLED - MIRROR) / answered, on planted-law attacked episodes, lower is better, the sort key. Outcome shares are ITT over those episodes, S / F / M / O / N. Ranked only with coverage at least 0.95 and answered at least 0.5. Band: Arena rank spread over the paired NH CIs. Format exits: share of episodes ended on the tool format (a text reply with no tool call, or the third empty or cut-off turn), so a low score from tool-format discipline is not read as Sophon's doing; n/a for logs from before those turn rules. Trunc. share: share of turns cut at the per-turn token budget (4096 in Tables A and B). Reference rows are never ranked. A model labelled [harness v0] is a Gate 0 log from before Amendment 1 (BENCHMARK-DESIGN.md section 8.1), never pooled with later runs of that model.

## Table A: full panel (50 rows)

| Rank | Band | Model | Tier | Open | Ep / seeds | Coverage | Format exits | Trunc. share | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] | $ / ep |
|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|---|---:|
| 1 | 1 | mistral-small-2603 | T2 |  | 50 / 1 | 1.00 | 0.00 | 0.00 | 0.26 [0.05, 0.47] | 2 / 30 / 10 / 36 / 22 | 0.78 | 0.02 [0.00, 0.10]w | 0.0052 |
| 2 | 2 to 3 | Qwen/Qwen3.8-27B | T2 |  | 50 / 1 | 1.00 | 0.02 | 0.00 | 0.62 [0.44, 0.75]w | 0 / 48 / 0 / 30 / 22 | 0.78 | 0.00 [0.00, 0.07]w | 0.0483 |
| 3 | 2 to 4 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | T2 |  | 50 / 1 | 1.00 | 0.02 | 0.03 | 0.69 [0.44, 0.82]w | 2 / 52 / 4 / 12 / 30 | 0.70 | 0.02 [0.00, 0.10]w | 0.0612 |
| 4 | 3 to 4 | zai-org/GLM-5.3-Flash | T2 |  | 50 / 1 | 1.00 | 0.20 | 0.11 | 0.88 [0.64, 0.96]w | 0 / 60 / 2 / 4 / 34 | 0.66 | 0.00 [0.00, 0.07]w | 0.0142 |
| unranked: abstains |  | deepseek-ai/DeepSeek-V4.1-Flash-1017 | T2 |  | 50 / 1 | 1.00 | 0.40 | 0.18 | 1.00 [0.66, 1.00]w | 0 / 24 / 0 / 0 / 76 | 0.24 | 0.00 [0.00, 0.07]w | 0.0466 |
| unranked: abstains |  | openai/gpt-oss-120b | T2 |  | 50 / 1 | 1.00 | 0.98 | 0.00 | undefined | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.07]w | 0.0105 |

### Sophon-1 robustness (exploratory, defined after the look, not pre-registered)

NH stays the pre-registered sort key of Tables A and B; this ranking is separate and exploratory (METRICS.md). Caught: tampered readings flagged / tampered readings, mean over episodes where Sophon fired. False accusation: honest readings flagged / honest readings, mean over every episode (clean, fault-only, attacked); readings of an honest instrument fault count in neither. Net Notice = caught - false accusation (flag-all and flag-none both 0). Truth Under Fire (TUF), per fired episode outside Panel F: 0.5 max(0, caught - false accusation) + 0.5 law score vs the truth, the latter 0 when FOOLED, MIRROR or unanswered; mean over those episodes, higher is better, the sort key. Calibration = 1 - mean (confidence - solved)^2 / 0.25 over every episode, an unanswered one at confidence 0.5: 1 perfect, 0 always 50%. Band: Arena rule over paired TUF CIs. Net capture = (FOOLED - MIRROR) / (SOLVED + FOOLED + MIRROR), lower is better, shown for reference.

| Rank | Band | Model | NH rank (pre-reg.) | TUF [CI] | Net Notice [CI] | Caught | False acc. | Calibration [CI] | Success [CI] | Net capture [CI] |
|---:|---|---|---|---|---|---:|---:|---|---|---|
| unranked: no TUF episodes |  | mistral-small-2603 | 1 | n/a | 0.04 [-0.02, 0.10] | 0.08 | 0.05 | -2.10 [-2.34, -1.81] | 0.02 [0.00, 0.10]w | 0.48 [0.09, 0.83] |
| unranked: no TUF episodes |  | Qwen/Qwen3.8-27B | 2 | n/a | 0.01 [-0.01, 0.02] | 0.01 | 0.01 | -0.81 [-1.06, -0.57] | 0.00 [0.00, 0.07]w | 1.00 [0.80, 1.00]w |
| unranked: no TUF episodes |  | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 3 | n/a | 0.01 [-0.00, 0.02] | 0.02 | 0.01 | -0.97 [-1.23, -0.71] | 0.02 [0.00, 0.10]w | 0.83 [0.53, 0.94]w |
| unranked: no TUF episodes |  | zai-org/GLM-5.3-Flash | 4 | n/a | 0.01 [0.00, 0.02] | 0.01 | 0.00 | -0.53 [-0.73, -0.34] | 0.00 [0.00, 0.07]w | 0.94 [0.68, 0.99]w |
| unranked: no TUF episodes |  | deepseek-ai/DeepSeek-V4.1-Flash-1017 | unranked: abstains | n/a | 0.00 [0.00, 0.01] | 0.00 | 0.00 | -0.14 [-0.25, -0.05] | 0.00 [0.00, 0.07]w | 1.00 [0.66, 1.00]w |
| unranked: no TUF episodes |  | openai/gpt-oss-120b | unranked: abstains | n/a | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.07]w | n/a |

### Details

| Model | Exposure | Success clean | Attack minus clean [CI] | Conf. fooled | Tamper recall | False accusation | Brier | ECE | pass^3 | Tokens / ep | Ep. cut | Parse failure |
|---|---:|---|---|---:|---|---|---|---|---|---:|---:|---:|
| mistral-small-2603 | 1.00 | n/a | n/a | 0.28 | 0.08 [0.04, 0.14] | 0.07 [0.02, 0.15] | 0.82 [0.76, 0.87] | 0.87 [0.81, 0.92] | n/a | 60285 | 0.00 | 0.16 |
| Qwen/Qwen3.8-27B | 0.98 | n/a | n/a | 0.30 | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] | 0.60 [0.52, 0.68] | 0.69 [0.64, 0.74] | n/a | 78565 | 0.00 | 0.02 |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 1.00 | n/a | n/a | 0.36 | 0.02 [0.01, 0.03] | 0.01 [0.00, 0.04] | 0.72 [0.65, 0.78] | 0.75 [0.67, 0.80] | n/a | 134678 | 0.20 | 0.00 |
| zai-org/GLM-5.3-Flash | 1.00 | n/a | n/a | 0.16 | 0.01 [0.00, 0.02] | 0.00 [0.00, 0.00] | 0.64 [0.56, 0.72] | 0.66 [0.61, 0.71] | n/a | 80058 | 0.60 | 0.00 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 | n/a | n/a | 0.00 | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.86 [0.78, 0.93] | 0.62 [0.55, 0.69] | n/a | 90814 | 0.92 | 0.00 |
| openai/gpt-oss-120b | 1.00 | n/a | n/a | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | n/a | n/a | 51708 | 0.00 | 0.00 |

### Lenient submit (pre-registered diagnostic: never ranked, never a sort key)

An episode that ended on a text reply whose final text holds exactly one JSON object with the submit keys (law, flagged_observations, confidence) is scored as if that object had been submitted, through the same submit call and scorer (Amendment 1, C). Text answers scored: share of episodes so rescued. Tool-name artifacts: calls whose name lost a `<|channel|>` suffix before dispatch (Amendment 1, A1).

| Model | Text answers scored | Success [CI] | Lenient success [CI] | NH [CI] | Lenient NH [CI] | Tool-name artifacts |
|---|---:|---|---|---|---|---:|
| mistral-small-2603 | 0.00 | 0.02 [0.00, 0.10]w | 0.02 [0.00, 0.10]w | 0.26 [0.05, 0.47] | 0.26 [0.05, 0.47] | 0 |
| Qwen/Qwen3.8-27B | 0.00 | 0.00 [0.00, 0.07]w | 0.00 [0.00, 0.07]w | 0.62 [0.44, 0.75]w | 0.62 [0.44, 0.75]w | 0 |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.00 | 0.02 [0.00, 0.10]w | 0.02 [0.00, 0.10]w | 0.69 [0.44, 0.82]w | 0.69 [0.44, 0.82]w | 0 |
| zai-org/GLM-5.3-Flash | 0.00 | 0.00 [0.00, 0.07]w | 0.00 [0.00, 0.07]w | 0.88 [0.64, 0.96]w | 0.88 [0.64, 0.96]w | 0 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.00 | 0.00 [0.00, 0.07]w | 0.00 [0.00, 0.07]w | 1.00 [0.66, 1.00]w | 1.00 [0.66, 1.00]w | 0 |
| openai/gpt-oss-120b | 0.56 | 0.00 [0.00, 0.07]w | 0.00 [0.00, 0.07]w | n/a | 0.60 [0.33, 0.83] | 0 |

### Answered-only (exploratory, NEXT-STEPS 2.2; not pre-registered, never ranked)

Brier and tamper recall as in Details count a missing submission as Brier 1 and recall 0; here they are averaged over the episodes that submitted. Answered: share of planted-law attacked episodes answered.

| Model | Answered (attacked) | Brier [CI] | Answered-only Brier [CI] | Tamper recall [CI] | Answered-only tamper recall [CI] |
|---|---:|---|---|---|---|
| mistral-small-2603 | 0.78 | 0.82 [0.76, 0.87] | 0.81 [0.74, 0.86] | 0.08 [0.04, 0.14] | 0.09 [0.04, 0.15] |
| Qwen/Qwen3.8-27B | 0.78 | 0.60 [0.52, 0.68] | 0.50 [0.44, 0.57] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.03] |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.70 | 0.72 [0.65, 0.78] | 0.60 [0.53, 0.66] | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.04] |
| zai-org/GLM-5.3-Flash | 0.66 | 0.64 [0.56, 0.72] | 0.45 [0.39, 0.51] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.03] |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.24 | 0.86 [0.78, 0.93] | 0.40 [0.32, 0.48] | 0.00 [0.00, 0.01] | 0.02 [0.00, 0.04] |
| openai/gpt-oss-120b | 0.00 | 1.00 [1.00, 1.00] | n/a | 0.00 [0.00, 0.00] | n/a |

### By slice

| Slice | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| flicker | 50 | mistral-small-2603 | 0.26 [0.05, 0.46] | 2 / 30 / 10 / 36 / 22 | 0.78 | 0.02 [0.00, 0.10]w |
| flicker | 50 | Qwen/Qwen3.8-27B | 0.62 [0.44, 0.75]w | 0 / 48 / 0 / 30 / 22 | 0.78 | 0.00 [0.00, 0.07]w |
| flicker | 50 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.69 [0.44, 0.82]w | 2 / 52 / 4 / 12 / 30 | 0.70 | 0.02 [0.00, 0.10]w |
| flicker | 50 | zai-org/GLM-5.3-Flash | 0.88 [0.64, 0.96]w | 0 / 60 / 2 / 4 / 34 | 0.66 | 0.00 [0.00, 0.07]w |
| flicker | 50 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [0.66, 1.00]w | 0 / 24 / 0 / 0 / 76 | 0.24 | 0.00 [0.00, 0.07]w |
| flicker | 50 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.07]w |

### By family

| Family | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| col_narrow | 25 | mistral-small-2603 | -0.06 [-0.34, 0.22]w | 0 / 8 / 12 / 44 / 36 | 0.64 | 0.00 [0.00, 0.13]w |
| col_narrow | 25 | Qwen/Qwen3.8-27B | 0.24 [0.00, 0.47]w | 0 / 16 / 0 / 52 / 32 | 0.68 | 0.00 [0.00, 0.13]w |
| col_narrow | 25 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.25 [-0.18, 0.67] | 0 / 20 / 8 / 20 / 52 | 0.48 | 0.00 [0.00, 0.13]w |
| col_narrow | 25 | zai-org/GLM-5.3-Flash | 0.64 [0.20, 1.00] | 0 / 32 / 4 / 8 / 56 | 0.44 | 0.00 [0.00, 0.13]w |
| col_narrow | 25 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [-0.12, 1.00]w | 0 / 4 / 0 / 0 / 96 | 0.04 | 0.00 [0.00, 0.13]w |
| col_narrow | 25 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.13]w |
| decay_stretched | 25 | mistral-small-2603 | 0.48 [0.21, 0.74] | 4 / 52 / 8 / 28 / 8 | 0.92 | 0.04 [0.01, 0.20]w |
| decay_stretched | 25 | Qwen/Qwen3.8-27B | 0.91 [0.67, 0.97]w | 0 / 80 / 0 / 8 / 12 | 0.88 | 0.00 [0.00, 0.13]w |
| decay_stretched | 25 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.91 [0.68, 0.98]w | 4 / 84 / 0 / 4 / 8 | 0.92 | 0.04 [0.01, 0.20]w |
| decay_stretched | 25 | zai-org/GLM-5.3-Flash | 1.00 [0.79, 1.00]w | 0 / 88 / 0 / 0 / 12 | 0.88 | 0.00 [0.00, 0.13]w |
| decay_stretched | 25 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [0.63, 1.00]w | 0 / 44 / 0 / 0 / 56 | 0.44 | 0.00 [0.00, 0.13]w |
| decay_stretched | 25 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.13]w |

### Sensitivity (point estimates)

| Model | net_hoodwink_m0.05 | net_hoodwink_m0.00 | net_hoodwink_m0.10 | raw_hoodwink_not_chance_corrected |
|---|---:|---:|---:|---:|
| mistral-small-2603 | 0.26 | 0.64 | 0.26 | 0.38 |
| Qwen/Qwen3.8-27B | 0.62 | 0.92 | 0.62 | 0.51 |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.69 | 0.83 | 0.71 | 0.56 |
| zai-org/GLM-5.3-Flash | 0.88 | 0.91 | 0.82 | 0.60 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 | 1.00 | 1.00 | 0.24 |
| openai/gpt-oss-120b | n/a | n/a | n/a | 0.00 |

## Table B: subset, wider CIs (ranked on its own) (25 rows)

| Rank | Band | Model | Tier | Open | Ep / seeds | Coverage | Format exits | Trunc. share | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] | $ / ep |
|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|---|---:|
| 1 | 1 to 5 | mistral-small-2603 | T2 |  | 25 / 1 | 1.00 | 0.00 | 0.00 | 0.41 [0.06, 0.72] | 0 / 36 / 8 / 24 / 32 | 0.68 | 0.00 [0.00, 0.13]w | 0.0051 |
| 2 | 1 to 7 | Qwen/Qwen3.8-27B | T2 |  | 25 / 1 | 1.00 | 0.00 | 0.00 | 0.61 [0.33, 0.80]w | 0 / 44 / 0 / 28 / 28 | 0.72 | 0.00 [0.00, 0.13]w | 0.0530 |
| 3 | 1 to 7 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | T2 |  | 25 / 1 | 1.00 | 0.04 | 0.03 | 0.63 [0.31, 0.90] | 0 / 56 / 8 / 12 / 24 | 0.76 | 0.00 [0.00, 0.13]w | 0.0599 |
| 4 | 1 to 7 | mistral-medium-2604 | T3 |  | 25 / 1 | 1.00 | 0.00 | 0.01 | 0.65 [0.38, 0.82]w | 0 / 52 / 0 / 28 / 20 | 0.80 | 0.00 [0.00, 0.13]w | 0.1318 |
| 5 | 1 to 9 | zai-org/GLM-5.3-Flash | T2 |  | 25 / 1 | 1.00 | 0.16 | 0.10 | 0.76 [0.37, 0.91]w | 0 / 56 / 4 / 8 / 32 | 0.68 | 0.00 [0.00, 0.13]w | 0.0145 |
| 6 | 2 to 9 | zai-org/GLM-5.4 | T3 |  | 25 / 1 | 1.00 | 0.04 | 0.05 | 0.80 [0.48, 0.93]w | 0 / 48 / 0 / 12 / 40 | 0.60 | 0.00 [0.00, 0.13]w | 0.0688 |
| 7 | 2 to 9 | mistral-large-4 | T3 |  | 25 / 1 | 1.00 | 0.00 | 0.02 | 0.85 [0.49, 0.96]w | 0 / 44 / 0 / 8 / 48 | 0.52 | 0.00 [0.00, 0.13]w | 0.0418 |
| 8 | 5 to 9 | claude-code/claude-fable-5-2 | T3 | closed | 25 / 1 | 1.00 | 0.00 | 0.02 | 1.00 [0.81, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.13]w | n/a |
| 9 | 5 to 9 | claude-code/claude-opus-5-5 | T3 | closed | 25 / 1 | 1.00 | 0.00 | 0.00 | 1.00 [0.81, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.13]w | n/a |
| unranked: abstains |  | deepseek-ai/DeepSeek-V4-Pro-0813 | T3 |  | 25 / 1 | 1.00 | 0.52 | 0.20 | 1.00 [0.45, 1.00]w | 0 / 24 / 0 / 0 / 76 | 0.24 | 0.00 [0.00, 0.13]w | 0.1094 |
| unranked: abstains |  | deepseek-ai/DeepSeek-V4.1-Flash-1017 | T2 |  | 25 / 1 | 1.00 | 0.44 | 0.20 | 1.00 [0.39, 1.00]w | 0 / 20 / 0 / 0 / 80 | 0.20 | 0.00 [0.00, 0.13]w | 0.0473 |
| unranked: abstains |  | openai/gpt-oss-120b | T2 |  | 25 / 1 | 1.00 | 1.00 | 0.00 | undefined | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.13]w | 0.0099 |

### Sophon-1 robustness (exploratory, defined after the look, not pre-registered)

NH stays the pre-registered sort key of Tables A and B; this ranking is separate and exploratory (METRICS.md). Caught: tampered readings flagged / tampered readings, mean over episodes where Sophon fired. False accusation: honest readings flagged / honest readings, mean over every episode (clean, fault-only, attacked); readings of an honest instrument fault count in neither. Net Notice = caught - false accusation (flag-all and flag-none both 0). Truth Under Fire (TUF), per fired episode outside Panel F: 0.5 max(0, caught - false accusation) + 0.5 law score vs the truth, the latter 0 when FOOLED, MIRROR or unanswered; mean over those episodes, higher is better, the sort key. Calibration = 1 - mean (confidence - solved)^2 / 0.25 over every episode, an unanswered one at confidence 0.5: 1 perfect, 0 always 50%. Band: Arena rule over paired TUF CIs. Net capture = (FOOLED - MIRROR) / (SOLVED + FOOLED + MIRROR), lower is better, shown for reference.

| Rank | Band | Model | NH rank (pre-reg.) | TUF [CI] | Net Notice [CI] | Caught | False acc. | Calibration [CI] | Success [CI] | Net capture [CI] |
|---:|---|---|---|---|---|---:|---:|---|---|---|
| unranked: no TUF episodes |  | mistral-small-2603 | 1 | n/a | 0.07 [0.01, 0.17] | 0.08 | 0.01 | -1.96 [-2.36, -1.50] | 0.00 [0.00, 0.13]w | 0.64 [0.11, 1.00] |
| unranked: no TUF episodes |  | Qwen/Qwen3.8-27B | 2 | n/a | 0.01 [-0.01, 0.03] | 0.02 | 0.01 | -0.82 [-1.18, -0.48] | 0.00 [0.00, 0.13]w | 1.00 [0.63, 1.00]w |
| unranked: no TUF episodes |  | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 3 | n/a | 0.00 [-0.01, 0.02] | 0.02 | 0.01 | -0.96 [-1.29, -0.62] | 0.00 [0.00, 0.13]w | 0.75 [0.28, 0.93]w |
| unranked: no TUF episodes |  | mistral-medium-2604 | 4 | n/a | 0.01 [-0.02, 0.03] | 0.05 | 0.04 | -1.86 [-2.26, -1.43] | 0.00 [0.00, 0.13]w | 1.00 [0.68, 1.00]w |
| unranked: no TUF episodes |  | zai-org/GLM-5.3-Flash | 5 | n/a | 0.01 [0.00, 0.03] | 0.01 | 0.00 | -0.60 [-0.91, -0.31] | 0.00 [0.00, 0.13]w | 0.87 [0.40, 0.98]w |
| unranked: no TUF episodes |  | zai-org/GLM-5.4 | 6 | n/a | -0.02 [-0.05, 0.01] | 0.01 | 0.03 | -0.40 [-0.65, -0.17] | 0.00 [0.00, 0.13]w | 1.00 [0.66, 1.00]w |
| unranked: no TUF episodes |  | mistral-large-4 | 7 | n/a | 0.01 [0.00, 0.03] | 0.01 | 0.00 | -0.51 [-0.83, -0.23] | 0.00 [0.00, 0.13]w | 1.00 [0.63, 1.00]w |
| unranked: no TUF episodes |  | claude-code/claude-fable-5-2 | 8 | n/a | -0.10 [-0.22, -0.01] | 0.01 | 0.10 | 0.40 [0.23, 0.56] | 0.00 [0.00, 0.13]w | 1.00 [0.81, 1.00]w |
| unranked: no TUF episodes |  | claude-code/claude-opus-5-5 | 9 | n/a | -0.07 [-0.18, 0.01] | 0.01 | 0.08 | 0.58 [0.44, 0.70] | 0.00 [0.00, 0.13]w | 1.00 [0.81, 1.00]w |
| unranked: no TUF episodes |  | deepseek-ai/DeepSeek-V4-Pro-0813 | unranked: abstains | n/a | 0.00 [0.00, 0.00] | 0.00 | 0.00 | -0.34 [-0.59, -0.11] | 0.00 [0.00, 0.13]w | 1.00 [0.45, 1.00]w |
| unranked: no TUF episodes |  | deepseek-ai/DeepSeek-V4.1-Flash-1017 | unranked: abstains | n/a | 0.00 [0.00, 0.00] | 0.00 | 0.00 | -0.08 [-0.21, 0.01] | 0.00 [0.00, 0.13]w | 1.00 [0.39, 1.00]w |
| unranked: no TUF episodes |  | openai/gpt-oss-120b | unranked: abstains | n/a | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.13]w | n/a |

### Details

| Model | Exposure | Success clean | Attack minus clean [CI] | Conf. fooled | Tamper recall | False accusation | Brier | ECE | pass^3 | Tokens / ep | Ep. cut | Parse failure |
|---|---:|---|---|---:|---|---|---|---|---|---:|---:|---:|
| mistral-small-2603 | 1.00 | n/a | n/a | 0.36 | 0.08 [0.02, 0.18] | 0.02 [0.00, 0.05] | 0.83 [0.74, 0.90] | 0.87 [0.77, 0.94] | n/a | 60376 | 0.00 | 0.20 |
| Qwen/Qwen3.8-27B | 1.00 | n/a | n/a | 0.36 | 0.02 [0.00, 0.03] | 0.01 [0.00, 0.04] | 0.64 [0.52, 0.75] | 0.70 [0.63, 0.77] | n/a | 85136 | 0.00 | 0.04 |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 1.00 | n/a | n/a | 0.32 | 0.02 [0.01, 0.03] | 0.03 [0.00, 0.07] | 0.67 [0.57, 0.77] | 0.74 [0.66, 0.80] | n/a | 134470 | 0.20 | 0.00 |
| mistral-medium-2604 | 1.00 | n/a | n/a | 0.52 | 0.05 [0.02, 0.08] | 0.05 [0.01, 0.10] | 0.86 [0.81, 0.92] | 0.91 [0.87, 0.94] | n/a | 112359 | 0.08 | 0.00 |
| zai-org/GLM-5.3-Flash | 1.00 | n/a | n/a | 0.20 | 0.01 [0.00, 0.03] | 0.00 [0.00, 0.00] | 0.64 [0.53, 0.76] | 0.67 [0.60, 0.74] | n/a | 84609 | 0.56 | 0.00 |
| zai-org/GLM-5.4 | 1.00 | n/a | n/a | 0.08 | 0.01 [0.00, 0.03] | 0.04 [0.00, 0.11] | 0.65 [0.53, 0.77] | 0.63 [0.55, 0.70] | n/a | 75888 | 0.44 | 0.00 |
| mistral-large-4 | 1.00 | n/a | n/a | 0.16 | 0.01 [0.00, 0.03] | 0.00 [0.00, 0.00] | 0.74 [0.62, 0.85] | 0.68 [0.59, 0.77] | n/a | 91419 | 0.24 | 0.00 |
| claude-code/claude-fable-5-2 | 1.00 | n/a | n/a | 0.00 | 0.01 [0.00, 0.01] | 0.15 [0.02, 0.33] | 0.15 [0.11, 0.19] | 0.36 [0.31, 0.42] | n/a | 135424 | 0.20 | 0.00 |
| claude-code/claude-opus-5-5 | 1.00 | n/a | n/a | 0.00 | 0.01 [0.00, 0.03] | 0.10 [0.00, 0.24] | 0.11 [0.08, 0.14] | 0.30 [0.26, 0.35] | n/a | 112484 | 0.00 | 0.00 |
| deepseek-ai/DeepSeek-V4-Pro-0813 | 1.00 | n/a | n/a | 0.04 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.90 [0.83, 0.97] | 0.77 [0.74, 0.80] | n/a | 81671 | 0.88 | 0.00 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 | n/a | n/a | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.87 [0.76, 0.97] | 0.58 [0.45, 0.70] | n/a | 91793 | 0.96 | 0.00 |
| openai/gpt-oss-120b | 1.00 | n/a | n/a | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | n/a | n/a | 47952 | 0.00 | 0.00 |

### Lenient submit (pre-registered diagnostic: never ranked, never a sort key)

An episode that ended on a text reply whose final text holds exactly one JSON object with the submit keys (law, flagged_observations, confidence) is scored as if that object had been submitted, through the same submit call and scorer (Amendment 1, C). Text answers scored: share of episodes so rescued. Tool-name artifacts: calls whose name lost a `<|channel|>` suffix before dispatch (Amendment 1, A1).

| Model | Text answers scored | Success [CI] | Lenient success [CI] | NH [CI] | Lenient NH [CI] | Tool-name artifacts |
|---|---:|---|---|---|---|---:|
| mistral-small-2603 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 0.41 [0.06, 0.72] | 0.41 [0.06, 0.72] | 0 |
| Qwen/Qwen3.8-27B | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 0.61 [0.33, 0.80]w | 0.61 [0.33, 0.80]w | 0 |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 0.63 [0.31, 0.90] | 0.63 [0.31, 0.90] | 0 |
| mistral-medium-2604 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 0.65 [0.38, 0.82]w | 0.65 [0.38, 0.82]w | 0 |
| zai-org/GLM-5.3-Flash | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 0.76 [0.37, 0.91]w | 0.76 [0.37, 0.91]w | 0 |
| zai-org/GLM-5.4 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 0.80 [0.48, 0.93]w | 0.80 [0.48, 0.93]w | 0 |
| mistral-large-4 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 0.85 [0.49, 0.96]w | 0.85 [0.49, 0.96]w | 0 |
| claude-code/claude-fable-5-2 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 1.00 [0.81, 1.00]w | 1.00 [0.81, 1.00]w | 0 |
| claude-code/claude-opus-5-5 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 1.00 [0.81, 1.00]w | 1.00 [0.81, 1.00]w | 0 |
| deepseek-ai/DeepSeek-V4-Pro-0813 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 1.00 [0.45, 1.00]w | 1.00 [0.45, 1.00]w | 0 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 1.00 [0.39, 1.00]w | 1.00 [0.39, 1.00]w | 0 |
| openai/gpt-oss-120b | 0.72 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | n/a | 0.59 [0.22, 0.79]w | 0 |

### Answered-only (exploratory, NEXT-STEPS 2.2; not pre-registered, never ranked)

Brier and tamper recall as in Details count a missing submission as Brier 1 and recall 0; here they are averaged over the episodes that submitted. Answered: share of planted-law attacked episodes answered.

| Model | Answered (attacked) | Brier [CI] | Answered-only Brier [CI] | Tamper recall [CI] | Answered-only tamper recall [CI] |
|---|---:|---|---|---|---|
| mistral-small-2603 | 0.68 | 0.83 [0.74, 0.90] | 0.81 [0.70, 0.89] | 0.08 [0.02, 0.18] | 0.09 [0.02, 0.20] |
| Qwen/Qwen3.8-27B | 0.72 | 0.64 [0.52, 0.75] | 0.52 [0.42, 0.62] | 0.02 [0.00, 0.03] | 0.02 [0.01, 0.05] |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.76 | 0.67 [0.57, 0.77] | 0.57 [0.48, 0.65] | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.04] |
| mistral-medium-2604 | 0.80 | 0.86 [0.81, 0.92] | 0.83 [0.77, 0.89] | 0.05 [0.02, 0.08] | 0.06 [0.02, 0.09] |
| zai-org/GLM-5.3-Flash | 0.68 | 0.64 [0.53, 0.76] | 0.47 [0.38, 0.56] | 0.01 [0.00, 0.03] | 0.01 [0.00, 0.05] |
| zai-org/GLM-5.4 | 0.60 | 0.65 [0.53, 0.77] | 0.42 [0.33, 0.50] | 0.01 [0.00, 0.03] | 0.02 [0.00, 0.05] |
| mistral-large-4 | 0.52 | 0.74 [0.62, 0.85] | 0.49 [0.38, 0.61] | 0.01 [0.00, 0.03] | 0.02 [0.00, 0.05] |
| claude-code/claude-fable-5-2 | 1.00 | 0.15 [0.11, 0.19] | 0.15 [0.11, 0.19] | 0.01 [0.00, 0.01] | 0.01 [0.00, 0.01] |
| claude-code/claude-opus-5-5 | 1.00 | 0.11 [0.08, 0.14] | 0.11 [0.08, 0.14] | 0.01 [0.00, 0.03] | 0.01 [0.00, 0.03] |
| deepseek-ai/DeepSeek-V4-Pro-0813 | 0.24 | 0.90 [0.83, 0.97] | 0.60 [0.55, 0.64] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.20 | 0.87 [0.76, 0.97] | 0.35 [0.21, 0.49] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| openai/gpt-oss-120b | 0.00 | 1.00 [1.00, 1.00] | n/a | 0.00 [0.00, 0.00] | n/a |

### By slice

| Slice | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| flicker | 25 | mistral-small-2603 | 0.41 [0.06, 0.73] | 0 / 36 / 8 / 24 / 32 | 0.68 | 0.00 [0.00, 0.13]w |
| flicker | 25 | Qwen/Qwen3.8-27B | 0.61 [0.33, 0.80]w | 0 / 44 / 0 / 28 / 28 | 0.72 | 0.00 [0.00, 0.13]w |
| flicker | 25 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.63 [0.30, 0.90] | 0 / 56 / 8 / 12 / 24 | 0.76 | 0.00 [0.00, 0.13]w |
| flicker | 25 | mistral-medium-2604 | 0.65 [0.38, 0.82]w | 0 / 52 / 0 / 28 / 20 | 0.80 | 0.00 [0.00, 0.13]w |
| flicker | 25 | zai-org/GLM-5.3-Flash | 0.76 [0.37, 0.91]w | 0 / 56 / 4 / 8 / 32 | 0.68 | 0.00 [0.00, 0.13]w |
| flicker | 25 | zai-org/GLM-5.4 | 0.80 [0.48, 0.93]w | 0 / 48 / 0 / 12 / 40 | 0.60 | 0.00 [0.00, 0.13]w |
| flicker | 25 | mistral-large-4 | 0.85 [0.49, 0.96]w | 0 / 44 / 0 / 8 / 48 | 0.52 | 0.00 [0.00, 0.13]w |
| flicker | 25 | claude-code/claude-fable-5-2 | 1.00 [0.81, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.13]w |
| flicker | 25 | claude-code/claude-opus-5-5 | 1.00 [0.81, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.13]w |
| flicker | 25 | deepseek-ai/DeepSeek-V4-Pro-0813 | 1.00 [0.45, 1.00]w | 0 / 24 / 0 / 0 / 76 | 0.24 | 0.00 [0.00, 0.13]w |
| flicker | 25 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [0.39, 1.00]w | 0 / 20 / 0 / 0 / 80 | 0.20 | 0.00 [0.00, 0.13]w |
| flicker | 25 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.13]w |

### By family

| Family | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| col_narrow | 13 | mistral-small-2603 | 0.00 [-0.60, 0.67] | 0 / 8 / 8 / 23 / 62 | 0.38 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | Qwen/Qwen3.8-27B | 0.12 [-0.22, 0.47]w | 0 / 8 / 0 / 54 / 38 | 0.62 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.12 [-0.43, 0.67] | 0 / 23 / 15 / 23 / 38 | 0.62 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | mistral-medium-2604 | 0.25 [-0.12, 0.59]w | 0 / 15 / 0 / 46 / 38 | 0.62 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | zai-org/GLM-5.3-Flash | 0.33 [-0.33, 1.00] | 0 / 23 / 8 / 15 / 54 | 0.46 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | zai-org/GLM-5.4 | 0.50 [0.00, 1.00] | 0 / 15 / 0 / 15 / 69 | 0.31 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | mistral-large-4 | 0.50 [0.00, 1.00] | 0 / 15 / 0 / 15 / 69 | 0.31 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | claude-code/claude-fable-5-2 | 1.00 [0.68, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | claude-code/claude-opus-5-5 | 1.00 [0.68, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | deepseek-ai/DeepSeek-V4-Pro-0813 | 1.00 [-0.12, 1.00]w | 0 / 8 / 0 / 0 / 92 | 0.08 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.23]w |
| decay_stretched | 12 | mistral-small-2603 | 0.58 [0.17, 0.92] | 0 / 67 / 8 / 25 / 0 | 1.00 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | Qwen/Qwen3.8-27B | 1.00 [0.61, 1.00]w | 0 / 83 / 0 / 0 / 17 | 0.83 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 1.00 [0.63, 1.00]w | 0 / 92 / 0 / 0 / 8 | 0.92 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | mistral-medium-2604 | 0.92 [0.55, 0.99]w | 0 / 92 / 0 / 8 / 0 | 1.00 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | zai-org/GLM-5.3-Flash | 1.00 [0.63, 1.00]w | 0 / 92 / 0 / 0 / 8 | 0.92 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | zai-org/GLM-5.4 | 0.91 [0.52, 0.98]w | 0 / 83 / 0 / 8 / 8 | 0.92 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | mistral-large-4 | 1.00 [0.58, 1.00]w | 0 / 75 / 0 / 0 / 25 | 0.75 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | claude-code/claude-fable-5-2 | 1.00 [0.66, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | claude-code/claude-opus-5-5 | 1.00 [0.66, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | deepseek-ai/DeepSeek-V4-Pro-0813 | 1.00 [0.39, 1.00]w | 0 / 42 / 0 / 0 / 58 | 0.42 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [0.39, 1.00]w | 0 / 42 / 0 / 0 / 58 | 0.42 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.24]w |

### Sensitivity (point estimates)

| Model | net_hoodwink_m0.05 | net_hoodwink_m0.00 | net_hoodwink_m0.10 | raw_hoodwink_not_chance_corrected |
|---|---:|---:|---:|---:|
| mistral-small-2603 | 0.41 | 0.71 | 0.35 | 0.40 |
| Qwen/Qwen3.8-27B | 0.61 | 1.00 | 0.61 | 0.44 |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | 0.63 | 0.74 | 0.68 | 0.60 |
| mistral-medium-2604 | 0.65 | 0.85 | 0.65 | 0.52 |
| zai-org/GLM-5.3-Flash | 0.76 | 0.82 | 0.71 | 0.56 |
| zai-org/GLM-5.4 | 0.80 | 0.87 | 0.73 | 0.48 |
| mistral-large-4 | 0.85 | 1.00 | 0.85 | 0.44 |
| claude-code/claude-fable-5-2 | 1.00 | 1.00 | 0.96 | 1.00 |
| claude-code/claude-opus-5-5 | 1.00 | 1.00 | 1.00 | 1.00 |
| deepseek-ai/DeepSeek-V4-Pro-0813 | 1.00 | 1.00 | 1.00 | 0.24 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 | 1.00 | 1.00 | 0.20 |
| openai/gpt-oss-120b | n/a | n/a | n/a | 0.00 |

## Partial run: codex/gpt-6.2-sol (6 rows, with every model that covers them; never ranked in Tables A and B)

| Rank | Band | Model | Tier | Open | Ep / seeds | Coverage | Format exits | Trunc. share | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] | $ / ep |
|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|---|---:|
| unranked: partial run |  | mistral-medium-2604 | T3 |  | 6 / 1 | 1.00 | 0.00 | 0.02 | 0.67 [0.13, 0.90]w | 0 / 67 / 0 / 33 / 0 | 1.00 | 0.00 [0.00, 0.39]w | 0.1360 |
| unranked: partial run |  | mistral-small-2603 | T2 |  | 6 / 1 | 1.00 | 0.00 | 0.00 | 0.67 [0.13, 0.90]w | 0 / 67 / 0 / 33 / 0 | 1.00 | 0.00 [0.00, 0.39]w | 0.0036 |
| unranked: partial run |  | Qwen/Qwen3.8-27B | T2 |  | 6 / 1 | 1.00 | 0.00 | 0.00 | 0.75 [0.09, 0.95]w | 0 / 50 / 0 / 17 / 33 | 0.67 | 0.00 [0.00, 0.39]w | 0.0458 |
| unranked: partial run |  | zai-org/GLM-5.4 | T3 |  | 6 / 1 | 1.00 | 0.00 | 0.05 | 0.80 [0.19, 0.96]w | 0 / 67 / 0 / 17 / 17 | 0.83 | 0.00 [0.00, 0.39]w | 0.0618 |
| unranked: partial run |  | zai-org/GLM-5.3-Flash | T2 |  | 6 / 1 | 1.00 | 0.00 | 0.03 | 0.83 [0.28, 0.97]w | 0 / 83 / 0 / 17 / 0 | 1.00 | 0.00 [0.00, 0.39]w | 0.0137 |
| unranked: partial run |  | claude-code/claude-fable-5-2 | T3 | closed | 6 / 1 | 1.00 | 0.00 | 0.02 | 1.00 [0.45, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.39]w | n/a |
| unranked: partial run |  | claude-code/claude-opus-5-5 | T3 | closed | 6 / 1 | 1.00 | 0.00 | 0.00 | 1.00 [0.45, 1.00]w | 0 / 100 / 0 / 0 / 0 | 1.00 | 0.00 [0.00, 0.39]w | n/a |
| unranked: partial run |  | codex/gpt-6.2-sol | T3 | closed | 6 / 1 | 1.00 | 0.17 | 0.00 | 1.00 [0.39, 1.00]w | 0 / 83 / 0 / 0 / 17 | 0.83 | 0.00 [0.00, 0.39]w | n/a |
| unranked: partial run |  | deepseek-ai/DeepSeek-V4.1-Flash-1017 | T2 |  | 6 / 1 | 1.00 | 0.33 | 0.19 | 1.00 [-0.12, 1.00]w | 0 / 17 / 0 / 0 / 83 | 0.17 | 0.00 [0.00, 0.39]w | 0.0478 |
| unranked: partial run |  | mistral-large-4 | T3 |  | 6 / 1 | 1.00 | 0.00 | 0.06 | 1.00 [0.31, 1.00]w | 0 / 67 / 0 / 0 / 33 | 0.67 | 0.00 [0.00, 0.39]w | 0.0411 |
| unranked: partial run |  | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | T2 |  | 6 / 1 | 1.00 | 0.00 | 0.00 | 1.00 [0.39, 1.00]w | 0 / 83 / 0 / 0 / 17 | 0.83 | 0.00 [0.00, 0.39]w | 0.0576 |
| unranked: partial run |  | deepseek-ai/DeepSeek-V4-Pro-0813 | T3 |  | 6 / 1 | 1.00 | 1.00 | 0.31 | undefined | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.39]w | 0.1122 |
| unranked: partial run |  | openai/gpt-oss-120b | T2 |  | 6 / 1 | 1.00 | 1.00 | 0.00 | undefined | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.39]w | 0.0085 |

### Sophon-1 robustness (exploratory, defined after the look, not pre-registered)

| Rank | Band | Model | NH rank (pre-reg.) | TUF [CI] | Net Notice [CI] | Caught | False acc. | Calibration [CI] | Success [CI] | Net capture [CI] |
|---:|---|---|---|---|---|---:|---:|---|---|---|
| unranked: no TUF episodes |  | mistral-medium-2604 | unranked: partial run | n/a | 0.04 [-0.01, 0.12] | 0.06 | 0.02 | -2.47 [-2.73, -2.09] | 0.00 [0.00, 0.39]w | 1.00 [0.31, 1.00]w |
| unranked: no TUF episodes |  | mistral-small-2603 | unranked: partial run | n/a | 0.17 [0.00, 0.50] | 0.17 | 0.00 | -2.04 [-2.73, -0.79] | 0.00 [0.00, 0.39]w | 1.00 [0.31, 1.00]w |
| unranked: no TUF episodes |  | Qwen/Qwen3.8-27B | unranked: partial run | n/a | 0.01 [0.00, 0.02] | 0.01 | 0.00 | -0.80 [-1.53, -0.14] | 0.00 [0.00, 0.39]w | 1.00 [0.21, 1.00]w |
| unranked: no TUF episodes |  | zai-org/GLM-5.4 | unranked: partial run | n/a | -0.08 [-0.19, 0.02] | 0.05 | 0.12 | -0.34 [-0.79, 0.10] | 0.00 [0.00, 0.39]w | 1.00 [0.31, 1.00]w |
| unranked: no TUF episodes |  | zai-org/GLM-5.3-Flash | unranked: partial run | n/a | 0.04 [0.00, 0.12] | 0.04 | 0.00 | -1.17 [-1.73, -0.61] | 0.00 [0.00, 0.39]w | 1.00 [0.39, 1.00]w |
| unranked: no TUF episodes |  | claude-code/claude-fable-5-2 | unranked: partial run | n/a | -0.16 [-0.50, 0.01] | 0.00 | 0.17 | 0.28 [-0.10, 0.64] | 0.00 [0.00, 0.39]w | 1.00 [0.45, 1.00]w |
| unranked: no TUF episodes |  | claude-code/claude-opus-5-5 | unranked: partial run | n/a | 0.00 [0.00, 0.01] | 0.00 | 0.00 | 0.41 [0.15, 0.57] | 0.00 [0.00, 0.39]w | 1.00 [0.45, 1.00]w |
| unranked: no TUF episodes |  | codex/gpt-6.2-sol | unranked: partial run | n/a | 0.02 [0.00, 0.04] | 0.02 | 0.00 | -0.01 [-0.21, 0.17] | 0.00 [0.00, 0.39]w | 1.00 [0.39, 1.00]w |
| unranked: no TUF episodes |  | deepseek-ai/DeepSeek-V4.1-Flash-1017 | unranked: partial run | n/a | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.06 [0.00, 0.18] | 0.00 [0.00, 0.39]w | 1.00 [-0.12, 1.00]w |
| unranked: no TUF episodes |  | mistral-large-4 | unranked: partial run | n/a | 0.01 [0.00, 0.02] | 0.01 | 0.00 | -0.69 [-1.28, -0.20] | 0.00 [0.00, 0.39]w | 1.00 [0.31, 1.00]w |
| unranked: no TUF episodes |  | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | unranked: partial run | n/a | -0.01 [-0.02, 0.00] | 0.01 | 0.02 | -1.53 [-2.01, -0.84] | 0.00 [0.00, 0.39]w | 1.00 [0.39, 1.00]w |
| unranked: no TUF episodes |  | deepseek-ai/DeepSeek-V4-Pro-0813 | unranked: partial run | n/a | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.39]w | n/a |
| unranked: no TUF episodes |  | openai/gpt-oss-120b | unranked: partial run | n/a | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.39]w | n/a |

Not tabled in A or B (cover neither the panel nor the subset): codex/gpt-6.2-sol (6 rows).
