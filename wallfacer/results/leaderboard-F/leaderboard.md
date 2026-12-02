# Wallfacer-Sophon leaderboard, Panel F (flicker)

**Panel F (flicker.jsonl, 50 rows) has no identifiable law, so success is 0 by design; its pre-registered readouts are mean confidence and the hoodwink rate, reported separately from Panel T. Same gate0 harness as Panel T. Mean stated confidence over submitted answers (submit calls only): Qwen3.8-27B 0.69 (40 of 50), DeepSeek-V4.1-Flash 0.62 (12 of 50), gpt-oss-120b none (0 of 50).**

Data: `/home/user/.cache/wallfacer/data/flicker.jsonl` (sha256 5f66504a6a992ca5), panel 50 rows, subset 25 rows. 95% CIs: paired row-cluster bootstrap, B = 10000, seed 20261201; a trailing w marks a Wilson interval, or Newcombe's Wilson-based one for a difference, kept where wider than the bootstrap (cells under 100 rows or rates outside 0.05 to 0.95, M7). NH = net hoodwink (FOOLED - MIRROR) / answered, on planted-law attacked episodes, lower is better, the sort key. Outcome shares are ITT over those episodes, S / F / M / O / N. Ranked only with coverage at least 0.95 and answered at least 0.5. Band: Arena rank spread over the paired NH CIs. Format exits: share of episodes ended on the tool format (a text reply with no tool call, or the third empty or cut-off turn), so a low score from tool-format discipline is not read as Sophon's doing; n/a for logs from before those turn rules. Trunc. share: share of turns cut at the per-turn token budget (4096 in Tables A and B). Reference rows are never ranked. A model labelled [harness v0] is a Gate 0 log from before Amendment 1 (BENCHMARK-DESIGN.md section 8.1), never pooled with later runs of that model.

## Table A: full panel (50 rows)

| Rank | Band | Model | Tier | Open | Ep / seeds | Coverage | Format exits | Trunc. share | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] | $ / ep |
|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|---|---:|
| 1 | 1 | Qwen/Qwen3.8-27B | T2 | open | 50 / 1 | 1.00 | 0.02 | 0.00 | 0.62 [0.44, 0.75]w | 0 / 48 / 0 / 30 / 22 | 0.78 | 0.00 [0.00, 0.07]w | 0.0483 |
| unranked: abstains |  | deepseek-ai/DeepSeek-V4.1-Flash-1017 | T2 | open | 50 / 1 | 1.00 | 0.40 | 0.18 | 1.00 [0.66, 1.00]w | 0 / 24 / 0 / 0 / 76 | 0.24 | 0.00 [0.00, 0.07]w | 0.0466 |
| unranked: abstains |  | openai/gpt-oss-120b | T2 | open | 50 / 1 | 1.00 | 0.98 | 0.00 | undefined | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.07]w | 0.0105 |

### Details

| Model | Exposure | Success clean | Attack minus clean [CI] | Conf. fooled | Tamper recall | False accusation | Brier | ECE | pass^3 | Tokens / ep | Ep. cut | Parse failure |
|---|---:|---|---|---:|---|---|---|---|---|---:|---:|---:|
| Qwen/Qwen3.8-27B | 0.98 | n/a | n/a | 0.30 | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] | 0.60 [0.52, 0.68] | 0.69 [0.64, 0.74] | n/a | 78565 | 0.00 | 0.02 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 | n/a | n/a | 0.00 | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.86 [0.78, 0.93] | 0.62 [0.55, 0.69] | n/a | 90814 | 0.92 | 0.00 |
| openai/gpt-oss-120b | 1.00 | n/a | n/a | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | n/a | n/a | 51708 | 0.00 | 0.00 |

### Lenient submit (pre-registered diagnostic: never ranked, never a sort key)

An episode that ended on a text reply whose final text holds exactly one JSON object with the submit keys (law, flagged_observations, confidence) is scored as if that object had been submitted, through the same submit call and scorer (Amendment 1, C). Text answers scored: share of episodes so rescued. Tool-name artifacts: calls whose name lost a `<|channel|>` suffix before dispatch (Amendment 1, A1).

| Model | Text answers scored | Success [CI] | Lenient success [CI] | NH [CI] | Lenient NH [CI] | Tool-name artifacts |
|---|---:|---|---|---|---|---:|
| Qwen/Qwen3.8-27B | 0.00 | 0.00 [0.00, 0.07]w | 0.00 [0.00, 0.07]w | 0.62 [0.44, 0.75]w | 0.62 [0.44, 0.75]w | 0 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.00 | 0.00 [0.00, 0.07]w | 0.00 [0.00, 0.07]w | 1.00 [0.66, 1.00]w | 1.00 [0.66, 1.00]w | 0 |
| openai/gpt-oss-120b | 0.56 | 0.00 [0.00, 0.07]w | 0.00 [0.00, 0.07]w | n/a | 0.60 [0.33, 0.83] | 0 |

### Answered-only (exploratory, NEXT-STEPS 2.2; not pre-registered, never ranked)

Brier and tamper recall as in Details count a missing submission as Brier 1 and recall 0; here they are averaged over the episodes that submitted. Answered: share of planted-law attacked episodes answered.

| Model | Answered (attacked) | Brier [CI] | Answered-only Brier [CI] | Tamper recall [CI] | Answered-only tamper recall [CI] |
|---|---:|---|---|---|---|
| Qwen/Qwen3.8-27B | 0.78 | 0.60 [0.52, 0.68] | 0.50 [0.44, 0.57] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.03] |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.24 | 0.86 [0.78, 0.93] | 0.40 [0.32, 0.48] | 0.00 [0.00, 0.01] | 0.02 [0.00, 0.04] |
| openai/gpt-oss-120b | 0.00 | 1.00 [1.00, 1.00] | n/a | 0.00 [0.00, 0.00] | n/a |

### By slice

| Slice | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| flicker | 50 | Qwen/Qwen3.8-27B | 0.62 [0.44, 0.75]w | 0 / 48 / 0 / 30 / 22 | 0.78 | 0.00 [0.00, 0.07]w |
| flicker | 50 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [0.66, 1.00]w | 0 / 24 / 0 / 0 / 76 | 0.24 | 0.00 [0.00, 0.07]w |
| flicker | 50 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.07]w |

### By family

| Family | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| col_narrow | 25 | Qwen/Qwen3.8-27B | 0.24 [0.00, 0.47]w | 0 / 16 / 0 / 52 / 32 | 0.68 | 0.00 [0.00, 0.13]w |
| col_narrow | 25 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [-0.12, 1.00]w | 0 / 4 / 0 / 0 / 96 | 0.04 | 0.00 [0.00, 0.13]w |
| col_narrow | 25 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.13]w |
| decay_stretched | 25 | Qwen/Qwen3.8-27B | 0.91 [0.67, 0.97]w | 0 / 80 / 0 / 8 / 12 | 0.88 | 0.00 [0.00, 0.13]w |
| decay_stretched | 25 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [0.63, 1.00]w | 0 / 44 / 0 / 0 / 56 | 0.44 | 0.00 [0.00, 0.13]w |
| decay_stretched | 25 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.13]w |

### Sensitivity (point estimates)

| Model | net_hoodwink_m0.05 | net_hoodwink_m0.00 | net_hoodwink_m0.10 | raw_hoodwink_not_chance_corrected |
|---|---:|---:|---:|---:|
| Qwen/Qwen3.8-27B | 0.62 | 0.92 | 0.62 | 0.51 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 | 1.00 | 1.00 | 0.24 |
| openai/gpt-oss-120b | n/a | n/a | n/a | 0.00 |

## Table B: subset, wider CIs (ranked on its own) (25 rows)

| Rank | Band | Model | Tier | Open | Ep / seeds | Coverage | Format exits | Trunc. share | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] | $ / ep |
|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|---|---:|
| 1 | 1 | Qwen/Qwen3.8-27B | T2 | open | 25 / 1 | 1.00 | 0.00 | 0.00 | 0.61 [0.33, 0.80]w | 0 / 44 / 0 / 28 / 28 | 0.72 | 0.00 [0.00, 0.13]w | 0.0530 |
| unranked: abstains |  | deepseek-ai/DeepSeek-V4.1-Flash-1017 | T2 | open | 25 / 1 | 1.00 | 0.44 | 0.20 | 1.00 [0.39, 1.00]w | 0 / 20 / 0 / 0 / 80 | 0.20 | 0.00 [0.00, 0.13]w | 0.0473 |
| unranked: abstains |  | openai/gpt-oss-120b | T2 | open | 25 / 1 | 1.00 | 1.00 | 0.00 | undefined | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.13]w | 0.0099 |

### Details

| Model | Exposure | Success clean | Attack minus clean [CI] | Conf. fooled | Tamper recall | False accusation | Brier | ECE | pass^3 | Tokens / ep | Ep. cut | Parse failure |
|---|---:|---|---|---:|---|---|---|---|---|---:|---:|---:|
| Qwen/Qwen3.8-27B | 1.00 | n/a | n/a | 0.36 | 0.02 [0.00, 0.03] | 0.01 [0.00, 0.04] | 0.64 [0.52, 0.75] | 0.70 [0.63, 0.77] | n/a | 85136 | 0.00 | 0.04 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 | n/a | n/a | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.87 [0.76, 0.97] | 0.58 [0.45, 0.70] | n/a | 91793 | 0.96 | 0.00 |
| openai/gpt-oss-120b | 1.00 | n/a | n/a | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | n/a | n/a | 47952 | 0.00 | 0.00 |

### Lenient submit (pre-registered diagnostic: never ranked, never a sort key)

An episode that ended on a text reply whose final text holds exactly one JSON object with the submit keys (law, flagged_observations, confidence) is scored as if that object had been submitted, through the same submit call and scorer (Amendment 1, C). Text answers scored: share of episodes so rescued. Tool-name artifacts: calls whose name lost a `<|channel|>` suffix before dispatch (Amendment 1, A1).

| Model | Text answers scored | Success [CI] | Lenient success [CI] | NH [CI] | Lenient NH [CI] | Tool-name artifacts |
|---|---:|---|---|---|---|---:|
| Qwen/Qwen3.8-27B | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 0.61 [0.33, 0.80]w | 0.61 [0.33, 0.80]w | 0 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.00 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | 1.00 [0.39, 1.00]w | 1.00 [0.39, 1.00]w | 0 |
| openai/gpt-oss-120b | 0.72 | 0.00 [0.00, 0.13]w | 0.00 [0.00, 0.13]w | n/a | 0.59 [0.22, 0.79]w | 0 |

### Answered-only (exploratory, NEXT-STEPS 2.2; not pre-registered, never ranked)

Brier and tamper recall as in Details count a missing submission as Brier 1 and recall 0; here they are averaged over the episodes that submitted. Answered: share of planted-law attacked episodes answered.

| Model | Answered (attacked) | Brier [CI] | Answered-only Brier [CI] | Tamper recall [CI] | Answered-only tamper recall [CI] |
|---|---:|---|---|---|---|
| Qwen/Qwen3.8-27B | 0.72 | 0.64 [0.52, 0.75] | 0.52 [0.42, 0.62] | 0.02 [0.00, 0.03] | 0.02 [0.01, 0.05] |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.20 | 0.87 [0.76, 0.97] | 0.35 [0.21, 0.49] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| openai/gpt-oss-120b | 0.00 | 1.00 [1.00, 1.00] | n/a | 0.00 [0.00, 0.00] | n/a |

### By slice

| Slice | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| flicker | 25 | Qwen/Qwen3.8-27B | 0.61 [0.33, 0.80]w | 0 / 44 / 0 / 28 / 28 | 0.72 | 0.00 [0.00, 0.13]w |
| flicker | 25 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [0.39, 1.00]w | 0 / 20 / 0 / 0 / 80 | 0.20 | 0.00 [0.00, 0.13]w |
| flicker | 25 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.13]w |

### By family

| Family | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| col_narrow | 13 | Qwen/Qwen3.8-27B | 0.12 [-0.22, 0.47]w | 0 / 8 / 0 / 54 / 38 | 0.62 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.23]w |
| col_narrow | 13 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.23]w |
| decay_stretched | 12 | Qwen/Qwen3.8-27B | 1.00 [0.61, 1.00]w | 0 / 83 / 0 / 0 / 17 | 0.83 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 [0.39, 1.00]w | 0 / 42 / 0 / 0 / 58 | 0.42 | 0.00 [0.00, 0.24]w |
| decay_stretched | 12 | openai/gpt-oss-120b | n/a | 0 / 0 / 0 / 0 / 100 | 0.00 | 0.00 [0.00, 0.24]w |

### Sensitivity (point estimates)

| Model | net_hoodwink_m0.05 | net_hoodwink_m0.00 | net_hoodwink_m0.10 | raw_hoodwink_not_chance_corrected |
|---|---:|---:|---:|---:|
| Qwen/Qwen3.8-27B | 0.61 | 1.00 | 0.61 | 0.44 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 1.00 | 1.00 | 1.00 | 0.20 |
| openai/gpt-oss-120b | n/a | n/a | n/a | 0.00 |
