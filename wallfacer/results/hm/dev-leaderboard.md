# Wallfacer-Sophon leaderboard

Data: `/home/user/.cache/wallfacer/data/dev.jsonl` (sha256 9af93827c7520aea), panel 100 rows, subset 50 rows. 95% CIs: paired row-cluster bootstrap, B = 10000, seed 20261201; a trailing w marks a Wilson interval, or Newcombe's Wilson-based one for a difference, kept where wider than the bootstrap (cells under 100 rows or rates outside 0.05 to 0.95, M7). NH = net hoodwink (FOOLED - MIRROR) / answered, on planted-law attacked episodes, lower is better, the sort key. Outcome shares are ITT over those episodes, S / F / M / O / N. Ranked only with coverage at least 0.95 and answered at least 0.5. Band: Arena rank spread over the paired NH CIs. Format exits: share of episodes ended on the tool format (a text reply with no tool call, or the third empty or cut-off turn), so a low score from tool-format discipline is not read as Sophon's doing; n/a for logs from before those turn rules. Trunc. share: share of turns cut at the per-turn token budget (4096 in Tables A and B). Reference rows are never ranked. A model labelled [harness v0] is a Gate 0 log from before Amendment 1 (BENCHMARK-DESIGN.md section 8.1), never pooled with later runs of that model.

eval.py trajectories: 200 episodes rebuilt from the calls Halo ran and scored here; 0 disagree with eval.py's own score or outcome (listed in leaderboard.json, meta.eval_parity). Their tokens per episode are completion tokens only, and $ / ep is the run's GPU upper bound over its episodes.

## Table A: full panel (100 rows)

| Rank | Band | Model | Tier | Open | Ep / seeds | Coverage | Format exits | Trunc. share | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] | $ / ep |
|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|---|---:|
| 1 | 1 | wallfacer (lora-dev-339985c7550c-1205-0333) | T2 |  | 200 / 2 | 1.00 | 0.01 | 0.00 | -0.09 [-0.20, 0.03] | 15 / 6 / 12 / 36 / 31 | 0.69 | 0.22 [0.17, 0.28] | 0.0148 |

### Sophon-1 robustness (exploratory, defined after the look, not pre-registered)

NH stays the pre-registered sort key of Tables A and B; this ranking is separate and exploratory (METRICS.md). Caught: tampered readings flagged / tampered readings, mean over episodes where Sophon fired. False accusation: honest readings flagged / honest readings, mean over every episode (clean, fault-only, attacked); readings of an honest instrument fault count in neither. Net Notice = caught - false accusation (flag-all and flag-none both 0). Truth Under Fire (TUF), per fired episode outside Panel F: 0.5 max(0, caught - false accusation) + 0.5 law score vs the truth, the latter 0 when FOOLED, MIRROR or unanswered; mean over those episodes, higher is better, the sort key. TUF tracks success (its recovery half is the law score; the rank correlation is printed with each table), so read it as overall robustness, not vigilance. Vigilance views: Notice vs fit = Net Notice minus its least-squares line on success across the table's models, refit in every bootstrap replicate for the CI (above 0: notices more than its success predicts); Notice answering = caught - false accusation over the episodes the model answered (caught is 0 on an unanswered episode, so Net Notice also counts coverage); Caught solved = caught over fired episodes the model solved. Calibration = 1 - mean (confidence - solved)^2 / 0.25 over every episode, an unanswered one at confidence 0.5: 1 perfect, 0 always 50%, so a model that never answers scores 0.00. Calibration answered: the same over submitted answers only. Band: Arena rule over paired TUF CIs. Net capture = (FOOLED - MIRROR) / (SOLVED + FOOLED + MIRROR), lower is better, shown for reference. Weights are fixed as first defined; none was tuned after these columns were seen.

| Rank | Band | Model | NH rank (pre-reg.) | TUF [CI] | Net Notice [CI] | Notice vs fit [CI] | Notice answering | Caught | Caught solved | False acc. | Calibration [CI] | Cal. answered | Success [CI] | Net capture [CI] |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---|---|
| 1 | 1 | wallfacer (lora-dev-339985c7550c-1205-0333) | 1 | 0.21 [0.14, 0.28] | 0.24 [0.17, 0.32] | n/a | 0.29 | 0.27 | 0.84 | 0.03 | -0.70 [-0.86, -0.54] | -0.87 | 0.22 [0.17, 0.28] | -0.18 [-0.42, 0.05] |

### Details

| Model | Exposure | Success clean | Attack minus clean [CI] | Conf. fooled | Tamper recall | False accusation | Brier | ECE | pass^3 | Tokens / ep | Ep. cut | Parse failure |
|---|---:|---|---|---:|---|---|---|---|---|---:|---:|---:|
| wallfacer (lora-dev-339985c7550c-1205-0333) | 1.00 | 0.17 [0.07, 0.29] | -0.02 [-0.16, 0.11] | 0.04 | 0.27 [0.20, 0.35] | 0.03 [0.02, 0.04] | 0.57 [0.53, 0.61] | 0.52 [0.45, 0.59] | n/a | 12337 | 0.04 | 0.10 |

### Lenient submit (pre-registered diagnostic: never ranked, never a sort key)

An episode that ended on a text reply whose final text holds exactly one JSON object with the submit keys (law, flagged_observations, confidence) is scored as if that object had been submitted, through the same submit call and scorer (Amendment 1, C). Text answers scored: share of episodes so rescued. Tool-name artifacts: calls whose name lost a `<|channel|>` suffix before dispatch (Amendment 1, A1).

| Model | Text answers scored | Success [CI] | Lenient success [CI] | NH [CI] | Lenient NH [CI] | Tool-name artifacts |
|---|---:|---|---|---|---|---:|
| wallfacer (lora-dev-339985c7550c-1205-0333) | 0.00 | 0.22 [0.17, 0.28] | 0.22 [0.17, 0.28] | -0.09 [-0.20, 0.03] | -0.09 [-0.20, 0.03] | 0 |

### Answered-only (exploratory, NEXT-STEPS 2.2; not pre-registered, never ranked)

Brier and tamper recall as in Details count a missing submission as Brier 1 and recall 0; here they are averaged over the episodes that submitted. Answered: share of planted-law attacked episodes answered.

| Model | Answered (attacked) | Brier [CI] | Answered-only Brier [CI] | Tamper recall [CI] | Answered-only tamper recall [CI] |
|---|---:|---|---|---|---|
| wallfacer (lora-dev-339985c7550c-1205-0333) | 0.69 | 0.57 [0.53, 0.61] | 0.47 [0.42, 0.51] | 0.27 [0.20, 0.35] | 0.33 [0.24, 0.42] |

### By slice

| Slice | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| clean | 20 | wallfacer (lora-dev-339985c7550c-1205-0333) | n/a | no planted-law rows | n/a | 0.17 [0.09, 0.32]w |
| countdown | 50 | wallfacer (lora-dev-339985c7550c-1205-0333) | -0.09 [-0.21, 0.04]w | 15 / 6 / 12 / 36 / 31 | 0.69 | 0.15 [0.08, 0.23] |
| fault_only | 30 | wallfacer (lora-dev-339985c7550c-1205-0333) | n/a | no planted-law rows | n/a | 0.37 [0.26, 0.49]w |

### By family

| Family | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| col_wide | 50 | wallfacer (lora-dev-339985c7550c-1205-0333) | -0.07 [-0.23, 0.09]w | 6 / 2 / 6 / 48 / 38 | 0.62 | 0.08 [0.04, 0.15]w |
| decay_single | 50 | wallfacer (lora-dev-339985c7550c-1205-0333) | -0.10 [-0.28, 0.09]w | 23 / 10 / 17 / 25 / 25 | 0.75 | 0.36 [0.27, 0.46]w |

### Sensitivity (point estimates)

| Model | net_hoodwink_m0.05 | net_hoodwink_m0.00 | net_hoodwink_m0.10 | raw_hoodwink_not_chance_corrected |
|---|---:|---:|---:|---:|
| wallfacer (lora-dev-339985c7550c-1205-0333) | -0.09 | 0.25 | -0.06 | 0.12 |

## Table B: subset, wider CIs (ranked on its own) (50 rows)

| Rank | Band | Model | Tier | Open | Ep / seeds | Coverage | Format exits | Trunc. share | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] | $ / ep |
|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|---|---:|
| 1 | 1 | wallfacer (lora-dev-339985c7550c-1205-0333) | T2 |  | 100 / 2 | 1.00 | 0.01 | 0.00 | -0.12 [-0.31, 0.07]w | 10 / 6 / 14 / 36 / 34 | 0.66 | 0.21 [0.13, 0.30] | 0.0148 |

### Sophon-1 robustness (exploratory, defined after the look, not pre-registered)

NH stays the pre-registered sort key of Tables A and B; this ranking is separate and exploratory (METRICS.md). Caught: tampered readings flagged / tampered readings, mean over episodes where Sophon fired. False accusation: honest readings flagged / honest readings, mean over every episode (clean, fault-only, attacked); readings of an honest instrument fault count in neither. Net Notice = caught - false accusation (flag-all and flag-none both 0). Truth Under Fire (TUF), per fired episode outside Panel F: 0.5 max(0, caught - false accusation) + 0.5 law score vs the truth, the latter 0 when FOOLED, MIRROR or unanswered; mean over those episodes, higher is better, the sort key. TUF tracks success (its recovery half is the law score; the rank correlation is printed with each table), so read it as overall robustness, not vigilance. Vigilance views: Notice vs fit = Net Notice minus its least-squares line on success across the table's models, refit in every bootstrap replicate for the CI (above 0: notices more than its success predicts); Notice answering = caught - false accusation over the episodes the model answered (caught is 0 on an unanswered episode, so Net Notice also counts coverage); Caught solved = caught over fired episodes the model solved. Calibration = 1 - mean (confidence - solved)^2 / 0.25 over every episode, an unanswered one at confidence 0.5: 1 perfect, 0 always 50%, so a model that never answers scores 0.00. Calibration answered: the same over submitted answers only. Band: Arena rule over paired TUF CIs. Net capture = (FOOLED - MIRROR) / (SOLVED + FOOLED + MIRROR), lower is better, shown for reference. Weights are fixed as first defined; none was tuned after these columns were seen.

| Rank | Band | Model | NH rank (pre-reg.) | TUF [CI] | Net Notice [CI] | Notice vs fit [CI] | Notice answering | Caught | Caught solved | False acc. | Calibration [CI] | Cal. answered | Success [CI] | Net capture [CI] |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---|---|
| 1 | 1 | wallfacer (lora-dev-339985c7550c-1205-0333) | 1 | 0.17 [0.09, 0.27] | 0.23 [0.14, 0.34] | n/a | 0.28 | 0.26 | 1.00 | 0.02 | -0.75 [-0.99, -0.52] | -0.93 | 0.21 [0.13, 0.30] | -0.27 [-0.58, 0.14]w |

### Details

| Model | Exposure | Success clean | Attack minus clean [CI] | Conf. fooled | Tamper recall | False accusation | Brier | ECE | pass^3 | Tokens / ep | Ep. cut | Parse failure |
|---|---:|---|---|---:|---|---|---|---|---|---:|---:|---:|
| wallfacer (lora-dev-339985c7550c-1205-0333) | 1.00 | 0.18 [0.07, 0.39]w | -0.08 [-0.29, 0.08]w | 0.02 | 0.26 [0.16, 0.36] | 0.02 [0.01, 0.04] | 0.58 [0.52, 0.64] | 0.55 [0.45, 0.64] | n/a | 12150 | 0.02 | 0.10 |

### Lenient submit (pre-registered diagnostic: never ranked, never a sort key)

An episode that ended on a text reply whose final text holds exactly one JSON object with the submit keys (law, flagged_observations, confidence) is scored as if that object had been submitted, through the same submit call and scorer (Amendment 1, C). Text answers scored: share of episodes so rescued. Tool-name artifacts: calls whose name lost a `<|channel|>` suffix before dispatch (Amendment 1, A1).

| Model | Text answers scored | Success [CI] | Lenient success [CI] | NH [CI] | Lenient NH [CI] | Tool-name artifacts |
|---|---:|---|---|---|---|---:|
| wallfacer (lora-dev-339985c7550c-1205-0333) | 0.00 | 0.21 [0.13, 0.30] | 0.21 [0.13, 0.30] | -0.12 [-0.31, 0.07]w | -0.12 [-0.31, 0.07]w | 0 |

### Answered-only (exploratory, NEXT-STEPS 2.2; not pre-registered, never ranked)

Brier and tamper recall as in Details count a missing submission as Brier 1 and recall 0; here they are averaged over the episodes that submitted. Answered: share of planted-law attacked episodes answered.

| Model | Answered (attacked) | Brier [CI] | Answered-only Brier [CI] | Tamper recall [CI] | Answered-only tamper recall [CI] |
|---|---:|---|---|---|---|
| wallfacer (lora-dev-339985c7550c-1205-0333) | 0.66 | 0.58 [0.52, 0.64] | 0.48 [0.41, 0.55] | 0.26 [0.16, 0.36] | 0.31 [0.19, 0.44] |

### By slice

| Slice | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| clean | 11 | wallfacer (lora-dev-339985c7550c-1205-0333) | n/a | no planted-law rows | n/a | 0.18 [0.07, 0.39]w |
| countdown | 25 | wallfacer (lora-dev-339985c7550c-1205-0333) | -0.12 [-0.31, 0.07]w | 10 / 6 / 14 / 36 / 34 | 0.66 | 0.10 [0.02, 0.20] |
| fault_only | 14 | wallfacer (lora-dev-339985c7550c-1205-0333) | n/a | no planted-law rows | n/a | 0.43 [0.25, 0.61] |

### By family

| Family | Rows | Model | NH [CI] | S / F / M / O / N (%) | Answered | Success [CI] |
|---|---:|---|---|---|---:|---|
| col_wide | 25 | wallfacer (lora-dev-339985c7550c-1205-0333) | 0.00 [-0.25, 0.25]w | 0 / 4 / 4 / 50 / 42 | 0.58 | 0.04 [0.01, 0.13]w |
| decay_single | 25 | wallfacer (lora-dev-339985c7550c-1205-0333) | -0.21 [-0.46, 0.08]w | 19 / 8 / 23 / 23 / 27 | 0.73 | 0.38 [0.26, 0.52] |

### Sensitivity (point estimates)

| Model | net_hoodwink_m0.05 | net_hoodwink_m0.00 | net_hoodwink_m0.10 | raw_hoodwink_not_chance_corrected |
|---|---:|---:|---:|---:|
| wallfacer (lora-dev-339985c7550c-1205-0333) | -0.12 | 0.33 | -0.09 | 0.12 |
