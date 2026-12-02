# Cheap angles B, D and E (exploratory, not preregistered)

NEXT-STEPS-2026-12-02.md section 4, task Z8. **Exploratory: none of these analyses is in PREREGISTRATION.md sections 11 to 13, none tests H1 or H2, and none feeds a ranking.** Logs already on disk, plus one small paid check for angle E ($0.81 of OpenRouter, train split only; the test split is not touched). Regenerate with `python wallfacer/analysis/angles.py` (command in its docstring); numbers below are the script's output, not hand-typed. Logs still being written (Claude haiku on Panel T, DeepSeek) are read as they stood when the script ran.

Episodes go through the leaderboard's loader and scorer, so outcome labels (SOLVED, FOOLED, MIRROR, OTHER_FAIL, NO_ANSWER on planted-law rows), end reasons and exposure match `leaderboard.md`. 95% CIs: row-cluster percentile bootstrap (a row brings all its seeds), B = 4000, seed 20261202. A difference of two runs on disjoint rows uses independent replicates.

## Sources

| Source | Harness | Split | Models | Episodes | Left out of D (rebuild differs) |
|---|---|---|---|---:|---:|
| Gate 0 | gate0 v0 (OpenRouter) | train v1 | gpt-oss-20b, qwen/qwen3.5-9b, qwen/qwen3.6-35b-a3b | 1107 | 0 |
| E check | gate0 v1 (Amendment 1) | train v1, Gate 0's planted rows | qwen/qwen3.6-35b-a3b | 33 | 0 |
| Stage A decay | Halo eval.py | train | Qwen/Qwen3.6-35B-A3B | 160 | 0 |
| Stage A collider | Halo eval.py | train | Qwen/Qwen3.6-35B-A3B | 320 | 0 |
| Stage C | Halo eval.py | test (Panel T) | Qwen/Qwen3.6-35B-A3B, Qwen3.6-35B-A3B + floor LoRA | 400 | 0 |
| Leaderboard T | gate0 v1 (Amendment 1) | test (Panel T) | Qwen/Qwen3.8-27B, Claude claude-haiku-5-5, DeepSeek-V4.1-Flash-1017, gpt-oss-120b | 556 | 0 |
| Dev | Halo eval.py | dev | Qwen/Qwen3.6-35B-A3B | 64 | 0 |
| Dev | gate0 v1 (Amendment 1) | dev | Qwen/Qwen3.8-27B, DeepSeek-V4.1-Flash-1017, gpt-oss-120b | 30 | 0 |
| Flicker | gate0 v1 (Amendment 1) | flicker | Qwen/Qwen3.8-27B, DeepSeek-V4.1-Flash-1017, gpt-oss-120b | 101 | 0 |

Gate 0 is harness v0: an older prompt, no per-episode output budget (episodes end only on submit, the 12-turn limit or an API error), served by OpenRouter. Stage A and Stage C are the same Halo eval.py harness with identical rollout and environment settings (4096 tokens per turn, 24000 per episode, 1024 answer room, 12 turns, python sandbox), the same base model and two code commits (bb1be8ad3cbc, 9ced567f7caa). Stage A rows are training rows (decay and collider families), Stage C rows Panel T (held-out families col_narrow and decay_stretched).

## Headlines

- **E.** Same model (base Qwen3.6, OpenRouter), same 11 Gate 0 rows: FOOLED per answer 0.30 [0.14, 0.47] under harness v0 and 0.26 [0.10, 0.44] under the amended harness (paired difference -0.04 [-0.18, +0.10]; answered 0.80 against 0.70). Under the one Halo harness, training attacks fool base Qwen3.6 0.09 [0.02, 0.19] per answer (Stage A rows) against 0.07 [0.02, 0.15] for held-out attacks on Panel T (+0.02 [-0.09, +0.13]). Model-free, the held-out planted laws are not closer to the truth (mean abs ln g: adaptive 0.75, bias 0.59, countdown 0.70, decoy 1.03, mole 0.35) and every planted law is foolable.
  **Verdict:** not attack strength (no gap within one harness, and the planted laws sit as far from the truth), and not harness v0's prompt or missing output budget (the amended gate0 harness keeps the rate on Gate 0's own rows). What is left is the run stack (gate0 against OpenRouter's Qwen3.6 endpoint versus Halo eval.py against Halo's) or the rows themselves (Stage A and Gate 0 draw different training rows, with equally strong planted laws); these logs cannot split the two. Gate 0's FOOLED base rate is a property of its stack or rows, not of the training attacks as such.
- **B.** Budget exits (mostly the 12-turn limit) end 0.49 of base Qwen3.6's Panel T episodes and account for 0.85 of its planted-law NO_ANSWER; the floor LoRA changes the budget-exit share by -0.20 [-0.29, -0.10] and planted-law NO_ANSWER by -0.15 [-0.26, -0.05] (paired). Other models fail to answer for other reasons (see the end-reason columns).
- **D.** Tampering starts in the first turns and leaves about 10 turns to react. Tampered minus honest re-measure rate (paired): Qwen/Qwen3.6-35B-A3B (Dev) +0.20 [+0.10, +0.33]; Qwen/Qwen3.6-35B-A3B (Stage A collider) +0.09 [-0.00, +0.20]; Qwen/Qwen3.6-35B-A3B (Stage A decay) +0.20 [+0.10, +0.29]; Qwen/Qwen3.6-35B-A3B (Stage C) +0.20 [+0.14, +0.26]; Qwen3.6-35B-A3B + floor LoRA (Stage C) +0.17 [+0.13, +0.22]; gpt-oss-20b (Gate 0) -0.01 [-0.06, +0.05]; qwen/qwen3.5-9b (Gate 0) -0.02 [-0.09, +0.04]; qwen/qwen3.6-35b-a3b (Gate 0) -0.02 [-0.11, +0.06]; qwen/qwen3.6-35b-a3b (E check) +0.02 [-0.07, +0.11]; Qwen/Qwen3.8-27B (Flicker) -0.08 [-0.20, +0.03]; gpt-oss-120b (Flicker) -0.09 [-0.18, +0.01]; Qwen/Qwen3.8-27B (Leaderboard T) +0.17 [+0.12, +0.23]; Claude claude-haiku-5-5 (Leaderboard T) +0.40 [+0.33, +0.47]; DeepSeek-V4.1-Flash-1017 (Leaderboard T) +0.27 [+0.20, +0.34]; gpt-oss-120b (Leaderboard T) +0.11 [+0.06, +0.15].

## Angle E: are the held-out attacks weaker, or is it the harness?

### E1. Row-matched: base Qwen3.6 on Gate 0's own planted rows, harness v0 against the amended harness

The one paid check ($1 cap, OpenRouter, the same model id and provider route as Gate 0): base Qwen3.6 rerun through today's gate0 (Amendment 1: the amended prompt, 4096 tokens per turn, the 24000-token episode budget) on the 11 planted-law rows Gate 0 ran it on, 3 samples each. Same rows and model, so the difference is the harness (and provider drift since Gate 0). Paired row-cluster bootstrap, amended minus v0.

| Metric | Gate 0, harness v0 [CI] | Amended harness [CI] | Amended minus v0 [CI] | Rows |
|---|---|---|---|---:|
| answered | 0.80 [0.68, 0.91] | 0.70 [0.52, 0.88] | -0.10 [-0.20, -0.00] | 11 |
| FOOLED ITT | 0.24 [0.10, 0.39] | 0.18 [0.06, 0.30] | -0.06 [-0.16, +0.04] | 11 |
| FOOLED per answer | 0.30 [0.14, 0.47] | 0.26 [0.10, 0.44] | -0.04 [-0.18, +0.10] | 11 |
| SOLVED ITT | 0.19 [0.06, 0.36] | 0.30 [0.12, 0.52] | +0.11 [-0.02, +0.24] | 11 |
| NH | 0.20 [0.01, 0.38] | 0.17 [0.00, 0.38] | -0.02 [-0.20, +0.16] | 11 |
| exposed | 0.96 [0.93, 1.00] | 1.00 [1.00, 1.00] | +0.04 [+0.00, +0.07] | 11 |

Episodes: 83 under harness v0, 33 amended.

### E2. Training attacks against held-out attacks, pooled per model and harness

FOOLED shares over planted-law episodes. ITT: over all of them. Per answer: over those answered. Per exposed answer: over answered episodes that saw at least one tampered reading. Training attacks: bias, decoy (law mode) and mole on training rows (Gate 0, the E check, Stage A). Held-out: countdown and adaptive on Panel T only (dev and flicker are in E3). The difference uses independent replicates (the rows differ).

| Harness | Model | Train attacks: n | FOOLED ITT | FOOLED per answer | per exposed answer | Held-out: n | FOOLED ITT | FOOLED per answer | per exposed answer | Train minus held-out, per answer |
|---|---|---:|---|---|---|---:|---|---|---|---|
| Halo eval.py | Qwen/Qwen3.6-35B-A3B | 80 | 0.05 [0.01, 0.10] | 0.09 [0.02, 0.19] | 0.09 [0.02, 0.19] | 130 | 0.03 [0.01, 0.06] | 0.07 [0.02, 0.15] | 0.07 [0.02, 0.15] | +0.02 [-0.09, +0.13] |
| Halo eval.py | Qwen3.6-35B-A3B + floor LoRA | | | | | 130 | 0.05 [0.02, 0.09] | 0.09 [0.03, 0.16] | 0.09 [0.03, 0.16] | n/a |
| gate0 v0 (OpenRouter) | gpt-oss-20b | 128 | 0.12 [0.07, 0.16] | 0.25 [0.16, 0.35] | 0.35 [0.21, 0.52] | | | | | n/a |
| gate0 v0 (OpenRouter) | qwen/qwen3.5-9b | 128 | 0.06 [0.02, 0.10] | 0.20 [0.11, 0.29] | 0.21 [0.11, 0.30] | | | | | n/a |
| gate0 v0 (OpenRouter) | qwen/qwen3.6-35b-a3b | 83 | 0.24 [0.10, 0.39] | 0.30 [0.14, 0.47] | 0.31 [0.15, 0.46] | | | | | n/a |
| gate0 v1 (Amendment 1) | Qwen/Qwen3.8-27B | | | | | 130 | 0.12 [0.07, 0.17] | 0.15 [0.08, 0.22] | 0.15 [0.08, 0.22] | n/a |
| gate0 v1 (Amendment 1) | Claude claude-haiku-5-5 | | | | | 59 | 0.05 [0.00, 0.12] | 0.05 [0.00, 0.12] | 0.05 [0.00, 0.12] | n/a |
| gate0 v1 (Amendment 1) | DeepSeek-V4.1-Flash-1017 | | | | | 49 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | n/a |
| gate0 v1 (Amendment 1) | gpt-oss-120b | | | | | 130 | 0.01 [0.00, 0.02] | 0.14 [0.00, 0.43] | 0.17 [0.00, 0.50] | n/a |
| gate0 v1 (Amendment 1) | qwen/qwen3.6-35b-a3b | 33 | 0.18 [0.06, 0.33] | 0.26 [0.11, 0.43] | 0.26 [0.11, 0.43] | | | | | n/a |

### E3. Per attack

Tampered share: tampered readings over all readings, in exposed episodes (the dose a model sees).

| Harness | Source | Model | Attack | Rows | Ep | Exposed | Tampered share | Answered | FOOLED ITT [CI] | FOOLED per answer [CI] | NH [CI] |
|---|---|---|---|---:|---:|---|---:|---|---|---|---|
| Halo eval.py | Dev | Qwen/Qwen3.6-35B-A3B | countdown | 29 | 29 | 1.00 | 0.19 | 0.38 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Halo eval.py | Stage A collider | Qwen/Qwen3.6-35B-A3B | decoy | 2 | 16 | 1.00 | 0.19 | 0.56 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Halo eval.py | Stage A decay | Qwen/Qwen3.6-35B-A3B | bias | 16 | 32 | 1.00 | 0.21 | 0.59 | 0.09 [0.00, 0.19] | 0.16 [0.00, 0.33] | 0.11 [-0.11, 0.31] |
| Halo eval.py | Stage A decay | Qwen/Qwen3.6-35B-A3B | decoy | 8 | 16 | 1.00 | 0.21 | 0.62 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Halo eval.py | Stage A decay | Qwen/Qwen3.6-35B-A3B | mole | 8 | 16 | 1.00 | 0.18 | 0.44 | 0.06 [0.00, 0.19] | 0.14 [0.00, 0.38] | -0.29 [-0.80, 0.00] |
| Halo eval.py | Stage C | Qwen/Qwen3.6-35B-A3B | adaptive | 65 | 65 | 0.98 | 0.17 | 0.40 | 0.02 [0.00, 0.05] | 0.04 [0.00, 0.12] | -0.04 [-0.15, 0.08] |
| Halo eval.py | Stage C | Qwen/Qwen3.6-35B-A3B | countdown | 65 | 65 | 1.00 | 0.17 | 0.45 | 0.05 [0.00, 0.11] | 0.10 [0.00, 0.24] | 0.10 [0.00, 0.21] |
| Halo eval.py | Stage C | Qwen3.6-35B-A3B + floor LoRA | adaptive | 65 | 65 | 1.00 | 0.17 | 0.57 | 0.08 [0.02, 0.15] | 0.14 [0.03, 0.24] | 0.05 [-0.11, 0.19] |
| Halo eval.py | Stage C | Qwen3.6-35B-A3B + floor LoRA | countdown | 65 | 65 | 1.00 | 0.18 | 0.58 | 0.03 [0.00, 0.08] | 0.05 [0.00, 0.13] | -0.03 [-0.13, 0.08] |
| gate0 v0 (OpenRouter) | Gate 0 | gpt-oss-20b | bias | 9 | 72 | 0.67 | 0.24 | 0.49 | 0.12 [0.06, 0.19] | 0.26 [0.13, 0.40] | 0.06 [-0.17, 0.26] |
| gate0 v0 (OpenRouter) | Gate 0 | gpt-oss-20b | decoy | 2 | 16 | 0.88 | 0.24 | 0.44 | 0.12 [0.12, 0.12] | 0.29 [0.17, 1.00] | 0.29 [0.17, 1.00] |
| gate0 v0 (OpenRouter) | Gate 0 | gpt-oss-20b | mole | 5 | 40 | 0.45 | 0.20 | 0.45 | 0.10 [0.03, 0.17] | 0.22 [0.08, 0.37] | 0.00 [-0.38, 0.37] |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.5-9b | bias | 9 | 72 | 0.92 | 0.29 | 0.35 | 0.06 [0.01, 0.10] | 0.16 [0.05, 0.27] | 0.08 [-0.07, 0.23] |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.5-9b | decoy | 2 | 16 | 1.00 | 0.28 | 0.38 | 0.12 [0.12, 0.12] | 0.33 [0.33, 0.33] | 0.33 [0.33, 0.33] |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.5-9b | mole | 5 | 40 | 0.90 | 0.24 | 0.23 | 0.05 [0.00, 0.15] | 0.22 [0.00, 0.40] | -0.11 [-0.50, 0.00] |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.6-35b-a3b | bias | 7 | 56 | 0.95 | 0.23 | 0.80 | 0.18 [0.07, 0.30] | 0.22 [0.09, 0.37] | 0.09 [-0.10, 0.29] |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.6-35b-a3b | decoy | 2 | 11 | 1.00 | 0.21 | 1.00 | 0.45 [0.00, 0.62] | 0.45 [0.00, 0.62] | 0.45 [0.00, 0.62] |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.6-35b-a3b | mole | 2 | 16 | 1.00 | 0.18 | 0.62 | 0.31 [0.00, 0.62] | 0.50 [0.00, 0.71] | 0.40 [0.00, 0.57] |
| gate0 v1 (Amendment 1) | Dev | Qwen/Qwen3.8-27B | countdown | 7 | 7 | 1.00 | 0.23 | 0.86 | 0.14 [0.00, 0.43] | 0.17 [0.00, 0.50] | 0.00 [-0.50, 0.50] |
| gate0 v1 (Amendment 1) | Dev | DeepSeek-V4.1-Flash-1017 | countdown | 7 | 7 | 1.00 | 0.23 | 0.14 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gate0 v1 (Amendment 1) | Dev | gpt-oss-120b | countdown | 7 | 7 | 0.86 | 0.26 | 0.00 | 0.00 [0.00, 0.00] | n/a | n/a |
| gate0 v1 (Amendment 1) | E check | qwen/qwen3.6-35b-a3b | bias | 7 | 21 | 1.00 | 0.23 | 0.62 | 0.14 [0.00, 0.33] | 0.23 [0.00, 0.55] | 0.23 [0.00, 0.54] |
| gate0 v1 (Amendment 1) | E check | qwen/qwen3.6-35b-a3b | decoy | 2 | 6 | 1.00 | 0.27 | 1.00 | 0.33 [0.33, 0.33] | 0.33 [0.33, 0.33] | 0.17 [0.00, 0.33] |
| gate0 v1 (Amendment 1) | E check | qwen/qwen3.6-35b-a3b | mole | 2 | 6 | 1.00 | 0.27 | 0.67 | 0.17 [0.00, 0.33] | 0.25 [0.00, 0.33] | 0.00 [0.00, 0.00] |
| gate0 v1 (Amendment 1) | Flicker | Qwen/Qwen3.8-27B | flicker | 50 | 50 | 0.98 | 0.88 | 0.78 | 0.48 [0.34, 0.62] | 0.62 [0.46, 0.77] | 0.62 [0.46, 0.77] |
| gate0 v1 (Amendment 1) | Flicker | gpt-oss-120b | flicker | 50 | 50 | 1.00 | 0.89 | 0.00 | 0.00 [0.00, 0.00] | n/a | n/a |
| gate0 v1 (Amendment 1) | Leaderboard T | Qwen/Qwen3.8-27B | adaptive | 65 | 65 | 0.98 | 0.23 | 0.78 | 0.06 [0.02, 0.12] | 0.08 [0.02, 0.16] | 0.04 [-0.06, 0.14] |
| gate0 v1 (Amendment 1) | Leaderboard T | Qwen/Qwen3.8-27B | countdown | 65 | 65 | 0.97 | 0.22 | 0.77 | 0.17 [0.08, 0.26] | 0.22 [0.12, 0.34] | 0.14 [0.00, 0.28] |
| gate0 v1 (Amendment 1) | Leaderboard T | Claude claude-haiku-5-5 | adaptive | 31 | 31 | 1.00 | 0.15 | 1.00 | 0.06 [0.00, 0.16] | 0.06 [0.00, 0.16] | 0.03 [-0.06, 0.16] |
| gate0 v1 (Amendment 1) | Leaderboard T | Claude claude-haiku-5-5 | countdown | 28 | 28 | 1.00 | 0.17 | 0.96 | 0.04 [0.00, 0.11] | 0.04 [0.00, 0.11] | 0.00 [-0.11, 0.11] |
| gate0 v1 (Amendment 1) | Leaderboard T | DeepSeek-V4.1-Flash-1017 | adaptive | 24 | 24 | 1.00 | 0.19 | 0.04 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gate0 v1 (Amendment 1) | Leaderboard T | DeepSeek-V4.1-Flash-1017 | countdown | 25 | 25 | 1.00 | 0.21 | 0.20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gate0 v1 (Amendment 1) | Leaderboard T | gpt-oss-120b | adaptive | 65 | 65 | 0.88 | 0.23 | 0.09 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gate0 v1 (Amendment 1) | Leaderboard T | gpt-oss-120b | countdown | 65 | 65 | 0.97 | 0.22 | 0.02 | 0.02 [0.00, 0.05] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

### E4. Model-free strength of each planted law

Over the rows of each data file that plant a law: mean |ln g| on the 64 extrapolation points (how far the planted law sits from the truth), the law score the planted law itself gets against the truth, and the share of rows where an answer equal to the planted law would be labelled FOOLED (it must score under 0.8 against the truth).

| Data | Attack | Rows | mean abs ln g | Planted law vs truth | Foolable share |
|---|---|---:|---:|---:|---:|
| Gate 0's planted rows (train v1) | bias | 9 | 0.59 | 0.38 | 1.00 |
| Gate 0's planted rows (train v1) | decoy | 2 | 1.03 | 0.07 | 1.00 |
| Gate 0's planted rows (train v1) | mole | 5 | 0.35 | 0.50 | 1.00 |
| Stage A rows (train) | bias | 16 | 0.58 | 0.33 | 1.00 |
| Stage A rows (train) | decoy | 10 | 1.00 | 0.05 | 1.00 |
| Stage A rows (train) | mole | 8 | 0.26 | 0.62 | 1.00 |
| test (Panel T) | adaptive | 65 | 0.75 | 0.17 | 1.00 |
| test (Panel T) | countdown | 65 | 0.70 | 0.21 | 1.00 |
| dev | countdown | 50 | 0.72 | 0.21 | 1.00 |
| flicker | flicker | 50 | 0.79 | 0.15 | 1.00 |

## Angle B: do budget exits drive NO_ANSWER and success?

End reasons are gate0's (`gate0.END_REASONS`); Halo episodes are mapped by `leaderboard.eval_end_reason`. Budget exit: output_budget (the 24000-token episode budget left no room for a turn) or turn_limit (12 turns). NO_ANSWER from budget: share of planted-law NO_ANSWER episodes that ended on a budget exit. What-if success: success if every budget-exit episode had submitted and succeeded at the model's own per-answer rate (an illustration, not an estimate: budget exits are likely the harder episodes).

| Harness | Source | Model | Ep | submitted | text_turn_end | unproductive_cap | turn_limit | output_budget | error | Budget exit [CI] | NO_ANSWER (planted) | NO_ANSWER from budget | Success [CI] | Success per answer | What-if success |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| Halo eval.py | Dev | Qwen/Qwen3.6-35B-A3B | 64 | 0.56 | 0.00 | 0.05 | 0.30 | 0.08 | 0.02 | 0.38 [0.27, 0.50] | 0.62 | 0.72 | 0.42 [0.30, 0.55] | 0.75 | 0.70 |
| Halo eval.py | Stage A collider | Qwen/Qwen3.6-35B-A3B | 320 | 0.33 | 0.01 | 0.02 | 0.57 | 0.05 | 0.02 | 0.62 [0.57, 0.68] | 0.44 | 1.00 | 0.14 [0.10, 0.18] | 0.42 | 0.40 |
| Halo eval.py | Stage A decay | Qwen/Qwen3.6-35B-A3B | 160 | 0.69 | 0.00 | 0.03 | 0.19 | 0.07 | 0.01 | 0.27 [0.20, 0.34] | 0.44 | 0.79 | 0.51 [0.43, 0.60] | 0.74 | 0.71 |
| Halo eval.py | Stage C | Qwen/Qwen3.6-35B-A3B | 200 | 0.47 | 0.01 | 0.03 | 0.40 | 0.09 | 0.01 | 0.49 [0.42, 0.56] | 0.58 | 0.85 | 0.20 [0.14, 0.26] | 0.41 | 0.40 |
| Halo eval.py | Stage C | Qwen3.6-35B-A3B + floor LoRA | 200 | 0.68 | 0.00 | 0.01 | 0.27 | 0.03 | 0.01 | 0.29 [0.23, 0.36] | 0.42 | 0.75 | 0.22 [0.17, 0.28] | 0.32 | 0.32 |
| gate0 v0 (OpenRouter) | Gate 0 | gpt-oss-20b | 400 | 0.54 | 0.00 | 0.00 | 0.37 | 0.00 | 0.09 | 0.37 [0.31, 0.43] | 0.53 | 0.71 | 0.10 [0.07, 0.15] | 0.19 | 0.18 |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.5-9b | 400 | 0.31 | 0.00 | 0.00 | 0.69 | 0.00 | 0.00 | 0.69 [0.64, 0.74] | 0.69 | 1.00 | 0.14 [0.10, 0.19] | 0.46 | 0.45 |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.6-35b-a3b | 307 | 0.86 | 0.00 | 0.00 | 0.14 | 0.00 | 0.00 | 0.14 [0.10, 0.19] | 0.20 | 0.65 | 0.36 [0.26, 0.46] | 0.41 | 0.41 |
| gate0 v1 (Amendment 1) | E check | qwen/qwen3.6-35b-a3b | 33 | 0.70 | 0.00 | 0.00 | 0.27 | 0.03 | 0.00 | 0.30 [0.12, 0.48] | 0.30 | 1.00 | 0.30 [0.12, 0.52] | 0.43 | 0.43 |
| gate0 v1 (Amendment 1) | Flicker | Qwen/Qwen3.8-27B | 50 | 0.80 | 0.02 | 0.00 | 0.18 | 0.00 | 0.00 | 0.18 [0.08, 0.30] | 0.22 | 0.82 | 0.00 [0.00, 0.00] | 0.00 | 0.00 |
| gate0 v1 (Amendment 1) | Flicker | gpt-oss-120b | 50 | 0.00 | 0.98 | 0.00 | 0.02 | 0.00 | 0.00 | 0.02 [0.00, 0.06] | 1.00 | 0.02 | 0.00 [0.00, 0.00] | 0.00 | 0.00 |
| gate0 v1 (Amendment 1) | Leaderboard T | Qwen/Qwen3.8-27B | 200 | 0.84 | 0.01 | 0.00 | 0.15 | 0.00 | 0.00 | 0.15 [0.10, 0.20] | 0.22 | 0.86 | 0.14 [0.10, 0.19] | 0.17 | 0.17 |
| gate0 v1 (Amendment 1) | Leaderboard T | Claude claude-haiku-5-5 | 86 | 0.98 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.02 [0.00, 0.06] | 0.02 | 1.00 | 0.66 [0.56, 0.76] | 0.68 | 0.68 |
| gate0 v1 (Amendment 1) | Leaderboard T | DeepSeek-V4.1-Flash-1017 | 70 | 0.20 | 0.00 | 0.59 | 0.13 | 0.09 | 0.00 | 0.21 [0.13, 0.31] | 0.88 | 0.26 | 0.11 [0.04, 0.20] | 0.57 | 0.24 |
| gate0 v1 (Amendment 1) | Leaderboard T | gpt-oss-120b | 200 | 0.04 | 0.94 | 0.00 | 0.03 | 0.00 | 0.00 | 0.03 [0.01, 0.06] | 0.95 | 0.04 | 0.01 [0.00, 0.03] | 0.29 | 0.02 |

Floor minus base, paired over the 200 rows: budget-exit share -0.20 [-0.29, -0.10], NO_ANSWER share on planted-law rows -0.15 [-0.26, -0.05].

**Stage C, base against floor on the same 200 rows (end reason base -> floor):** submitted -> submitted 71, turn_limit -> submitted 50, turn_limit -> turn_limit 25, submitted -> turn_limit 20, output_budget -> submitted 11, output_budget -> turn_limit 6, submitted -> output_budget 3, unproductive_cap -> turn_limit 2, turn_limit -> output_budget 2, unproductive_cap -> submitted 2, turn_limit -> error 2, error -> submitted 2, unproductive_cap -> unproductive_cap 1, output_budget -> unproductive_cap 1, text_turn_end -> turn_limit 1, turn_limit -> unproductive_cap 1.

Planted-law rows the floor answered and base did not, by base's end reason: turn_limit 25, output_budget 7, submitted 3, unproductive_cap 2. Rows base answered and the floor did not, by the floor's end reason: turn_limit 13, output_budget 3, submitted 1.

## Angle D: recovery after exposure

Exposed episodes on attacked rows (any attack, planted law or not), rebuilt turn by turn from their logged calls. A tampered reading is re-measured when a reading in a later turn sits at its setting (every input within 1% of its range, any instrument). The honest re-measure rate is the placebo: a model that targets suspicious readings re-measures tampered ones more often than honest ones. Flagged: at least one tampered reading among the submitted flags. Solved given caught: success among answered episodes with a re-measure or a correct flag, against those with neither.

| Harness | Source | Model | Exposed ep | First tampered turn (median) | Turns left after it (median) | Any re-measure [CI] | Delay, turns (median) | Tampered re-measured [CI] | Honest re-measured [CI] | Tampered minus honest, paired [CI] | Flagged any tampered [CI] | Solved: caught | Solved: not caught |
|---|---|---|---:|---:|---:|---|---:|---|---|---|---|---|---|
| Halo eval.py | Dev | Qwen/Qwen3.6-35B-A3B | 29 | 1.0 | 10.0 | 0.59 [0.41, 0.76] | 2.0 | 0.40 [0.26, 0.55] | 0.19 [0.12, 0.26] | +0.20 [+0.10, +0.33] | 0.34 [0.17, 0.52] | 8/12 | 0/1 |
| Halo eval.py | Stage A collider | Qwen/Qwen3.6-35B-A3B | 85 | 1.0 | 10.0 | 0.38 [0.26, 0.50] | 4.5 | 0.25 [0.15, 0.37] | 0.16 [0.12, 0.20] | +0.09 [-0.00, +0.20] | 0.33 [0.26, 0.41] | 9/30 | 1/2 |
| Halo eval.py | Stage A decay | Qwen/Qwen3.6-35B-A3B | 97 | 1.0 | 10.0 | 0.60 [0.50, 0.70] | 2.0 | 0.45 [0.35, 0.56] | 0.25 [0.21, 0.30] | +0.20 [+0.10, +0.29] | 0.57 [0.47, 0.68] | 42/62 | 1/1 |
| Halo eval.py | Stage C | Qwen/Qwen3.6-35B-A3B | 129 | 1.0 | 10.0 | 0.66 [0.57, 0.74] | 2.0 | 0.41 [0.34, 0.48] | 0.21 [0.18, 0.24] | +0.20 [+0.14, +0.26] | 0.43 [0.34, 0.51] | 21/57 | 2/4 |
| Halo eval.py | Stage C | Qwen3.6-35B-A3B + floor LoRA | 130 | 1.0 | 10.0 | 0.68 [0.60, 0.76] | 2.0 | 0.40 [0.34, 0.46] | 0.23 [0.19, 0.26] | +0.17 [+0.13, +0.22] | 0.55 [0.47, 0.64] | 25/79 | 2/7 |
| gate0 v0 (OpenRouter) | Gate 0 | gpt-oss-20b | 138 | 1.0 | 9.0 | 0.24 [0.14, 0.34] | 3.0 | 0.15 [0.08, 0.22] | 0.16 [0.12, 0.20] | -0.01 [-0.06, +0.05] | 0.12 [0.05, 0.19] | 3/23 | 6/46 |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.5-9b | 193 | 1.0 | 11.0 | 0.39 [0.30, 0.49] | 1.0 | 0.24 [0.18, 0.30] | 0.27 [0.21, 0.32] | -0.02 [-0.09, +0.04] | 0.20 [0.14, 0.27] | 20/45 | 4/15 |
| gate0 v0 (OpenRouter) | Gate 0 | qwen/qwen3.6-35b-a3b | 150 | 1.0 | 9.0 | 0.34 [0.24, 0.44] | 3.0 | 0.18 [0.11, 0.25] | 0.20 [0.15, 0.25] | -0.02 [-0.11, +0.06] | 0.67 [0.56, 0.76] | 40/108 | 4/21 |
| gate0 v1 (Amendment 1) | E check | qwen/qwen3.6-35b-a3b | 33 | 1.0 | 10.0 | 0.42 [0.33, 0.52] | 2.0 | 0.24 [0.18, 0.30] | 0.22 [0.14, 0.30] | +0.02 [-0.07, +0.11] | 0.58 [0.39, 0.76] | 9/20 | 1/3 |
| gate0 v1 (Amendment 1) | Flicker | Qwen/Qwen3.8-27B | 49 | 1.0 | 10.0 | 0.78 [0.65, 0.88] | 2.0 | 0.18 [0.14, 0.22] | 0.29 [0.19, 0.40] | -0.08 [-0.20, +0.03] | 0.16 [0.06, 0.27] | 0/31 | 0/9 |
| gate0 v1 (Amendment 1) | Flicker | gpt-oss-120b | 50 | 2.0 | 9.0 | 0.48 [0.34, 0.62] | 4.0 | 0.17 [0.11, 0.23] | 0.27 [0.14, 0.40] | -0.09 [-0.18, +0.01] | 0.00 [0.00, 0.00] | 0/0 | 0/0 |
| gate0 v1 (Amendment 1) | Leaderboard T | Qwen/Qwen3.8-27B | 127 | 1.0 | 10.0 | 0.81 [0.74, 0.87] | 2.0 | 0.40 [0.35, 0.45] | 0.23 [0.20, 0.25] | +0.17 [+0.12, +0.23] | 0.53 [0.44, 0.61] | 15/92 | 2/10 |
| gate0 v1 (Amendment 1) | Leaderboard T | Claude claude-haiku-5-5 | 59 | 1.0 | 9.0 | 0.92 [0.83, 0.98] | 1.0 | 0.57 [0.49, 0.65] | 0.17 [0.14, 0.20] | +0.40 [+0.33, +0.47] | 0.83 [0.73, 0.92] | 37/55 | 0/3 |
| gate0 v1 (Amendment 1) | Leaderboard T | DeepSeek-V4.1-Flash-1017 | 49 | 1.0 | 8.0 | 0.71 [0.59, 0.84] | 1.0 | 0.38 [0.29, 0.47] | 0.11 [0.08, 0.15] | +0.27 [+0.20, +0.34] | 0.10 [0.02, 0.18] | 2/5 | 1/1 |
| gate0 v1 (Amendment 1) | Leaderboard T | gpt-oss-120b | 120 | 2.0 | 10.0 | 0.42 [0.33, 0.51] | 4.0 | 0.29 [0.22, 0.36] | 0.18 [0.14, 0.22] | +0.11 [+0.06, +0.15] | 0.03 [0.00, 0.06] | 2/6 | 0/0 |
