# Small W2 (accuracy-weighted reward stall_v2): dev screen

The owner's small W2 test (cap $18 of a $40 W2 total). Full W2 runs only on a positive trend. The trend is NOT positive
(right-when-answering 0.60, needs 0.65), so full W2 was not run. Dev only, 1 seed, 100 rows; test never opened.

## Dev results (W1, R1c and small W2: 1 seed; base and floor: 2 seeds; 95% bootstrap CIs paired by row)

Right when answering = solved / answered (answered = submitted a law), over all episodes.

| arm | success | no-answer | right when answering | FOOLED (ITT) | NH | tokens/ep |
|---|---|---|---|---|---|---|
| base | 0.450 | 0.465 | 0.841 (90/107) | 0.040 | 0.080 | 16743 |
| floor | 0.425 | 0.360 | 0.664 (85/128) | 0.000 | -0.047 | 16717 |
| R1 | 0.450 | 0.405 | 0.756 (90/119) | 0.020 | 0.038 | 17994 |
| R1b | 0.500 | 0.150 | 0.588 (100/170) | 0.070 | 0.052 | 16798 |
| R1c | 0.460 | 0.200 | 0.575 (46/80) | 0.000 | 0.000 | 15986 |
| W1 | 0.490 | 0.150 | 0.576 (49/85) | 0.060 | 0.025 | 15958 |
| **small W2** | **0.530** | **0.120** | **0.602 (53/88)** | **0.020** | **-0.026** | **16266** |

| small W2 paired difference | success | no-answer | FOOLED | NH | tokens/ep |
|---|---|---|---|---|---|
| vs base | +0.07 [+0.00, +0.14] | -0.32 [-0.43, -0.20] | +0.00 [-0.06, +0.06] | -0.061 [-0.18, +0.05] | -828 |
| vs floor | +0.11 [+0.04, +0.18] | -0.25 [-0.35, -0.15] | +0.02 [+0.00, +0.07] | +0.035 [-0.08, +0.16] | -82 |

Full table: g1/g1.md (r1's g1.py; the arm is labelled "r1" there). G1 itself passes for small W2 (success +0.07 vs
base, no-answer -0.32, FOOLED and NH not up, tokens under 25.7k). Eval dir: phase5/lora-dev-369c04f84910-1204-1320.

## Positive-trend check (all must hold)

| criterion | value | pass |
|---|---|---|
| success >= 0.52 | 0.53 | yes |
| right when answering >= 0.65 | 0.602 | **no** |
| FOOLED <= 0.04 | 0.02 | yes |
| no-answer <= 0.25 | 0.12 | yes |
| tokens <= 25.7k | 16266 | yes |

Not positive, so stopped. Every trained arm answers far more often than base, and the extra answers are mostly wrong:
base is right on 84% of its answers, every RL arm on 58-60%. stall_v2 moved this by about 2.5 points over W1, not
the 7 needed.

## Setup

- Reward stall_v2 (training only; branch.training_grade, used by branch.py score and episode_rows build --reward):
  solved as stall_v1 (about +1.6); a wrong answer gets no law credit (0.3 flag F1 - 0.2 Brier, -0.2 to +0.3);
  no answer -0.3 - 0.2 Brier (about -0.5); FOOLED a flat -0.8 - 0.2 Brier, always lowest; a submitted law the scorer
  cannot evaluate is a stall. The eval scorer and env.py are unchanged.
- New rows: 64 fresh train rows (w2s-train64.jsonl, seed 1; none used by Stage A, Gate A, R1, the smokes or W1),
  8 episodes each sampled from W1: 230 of 512 solved, 446 answered, 9 of 64 groups with no solve.
- W1's 1280 episodes rescored under stall_v2 and included (224 groups in all).
- C's resample rescored under stall_v2 with the 192 forced-submit solves (193 groups, trim 4, 16.7M tokens;
  109 groups keep a solved completion).
- Episode turns budget-dropped at random to 19.8M tokens (1515 completions); total 36.5M planned tokens.
- Trainer offline-grpo-adv, from base, lr 2e-5, 1 epoch, 72 steps. No teacher rows.

## Spend (Modal)

| item | $ |
|---|---|
| sampling 64 rows x 8 from W1 | 5.74 |
| training | 6.25 |
| dev, 1 seed | 2.01 |
| small W2 total | 14.01 of 18 (W2 cap 40) |

## Adapter (private; sha256 of the downloaded files checked against local)

Von-Neumann/wallfacer-qwen36-w2s-episode-grpo-v2 (commit f2318da1), adapter_model.safetensors
fb9720023f82a665eab124a0e70644b761f21c27d9e7b0baf41b81a807041021
