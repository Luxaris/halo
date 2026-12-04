# W2 (whole-episode offline GRPO, stall_v2, sampled from small W2): dev screen

Run on Main's go after small W2 (W1 to small W2 moved success, right-when-answering, FOOLED and NH the right way).
Budget: the remaining $26 of the $40 W2 cap. Dev only (2 seeds x 100 rows); test never opened. Stopped after W2.

## Dev results (2 seeds x 100 rows unless noted; 95% bootstrap CIs paired by row)

Right when answering = solved / answered (answered = submitted a law).

| arm | success | no-answer | right when answering | FOOLED (ITT) | NH | tokens/ep |
|---|---|---|---|---|---|---|
| base | 0.450 | 0.465 | 0.841 (90/107) | 0.040 | 0.080 | 16743 |
| floor | 0.425 | 0.360 | 0.664 (85/128) | 0.000 | -0.047 | 16717 |
| R1 | 0.450 | 0.405 | 0.756 (90/119) | 0.020 | 0.038 | 17994 |
| R1b | 0.500 | 0.150 | 0.588 (100/170) | 0.070 | 0.052 | 16798 |
| R1c (1 seed) | 0.460 | 0.200 | 0.575 (46/80) | 0.000 | 0.000 | 15986 |
| W1 (1 seed) | 0.490 | 0.150 | 0.576 (49/85) | 0.060 | 0.025 | 15958 |
| small W2 | 0.510 | 0.115 | 0.576 (102/177) | 0.040 | 0.024 | 16043 |
| **W2** | **0.485** | **0.125** | **0.554 (97/175)** | **0.070** | **0.050** | **16055** |

Small W2's second seed came in at 0.49 success (first seed 0.53), so its 2-seed figures sit below the 1-seed screen.

| paired difference | success | no-answer | FOOLED | NH | tokens/ep |
|---|---|---|---|---|---|
| W2 - base | +0.035 [-0.025, +0.09] | -0.34 [-0.435, -0.245] | +0.03 [-0.03, +0.10] | -0.03 [-0.16, +0.08] | -688 |
| W2 - floor | +0.06 [+0.00, +0.115] | -0.235 [-0.32, -0.15] | +0.07 [+0.03, +0.12] | +0.097 [-0.01, +0.21] | -662 |
| small W2 - base | +0.06 [+0.00, +0.12] | -0.35 [-0.435, -0.27] | +0.00 [-0.05, +0.05] | -0.056 [-0.16, +0.04] | -700 |
| small W2 - floor | +0.085 [+0.03, +0.14] | -0.245 [-0.32, -0.175] | +0.04 [+0.01, +0.08] | +0.071 [-0.01, +0.17] | -674 |

Full tables: g1/g1.md (W2) and w2s-2seed-g1/g1.md (small W2, both seeds; the arm is labelled "r1" in both).
G1: W2 fails (success +0.035 vs base, needs +0.05); small W2 with 2 seeds passes (success +0.06, no-answer -0.35,
FOOLED +0.00, NH -0.06, tokens 16043). Eval dirs: phase5/lora-dev-faf4ff3fd9c8-1204-1615 (W2),
phase5/lora-dev-369c04f84910-1204-1320 and lora-dev-e297dae0414d-1204-1345 (small W2 seeds).

## Reading

The iteration did not compound. W2 sits at or below small W2 on every criterion: success 0.485 vs 0.51, right when
answering 0.554 vs 0.576, FOOLED 0.07 vs 0.04. All RL arms answer about 85-88% of the time and are right on about
55-59% of those answers, against base's 84% on the 53% it answers: the training turns stalls into answers, and most
of the new answers are wrong. The best checkpoint on dev is small W2.

## Setup

- Rows: 96 fresh train rows (w2-train96.jsonl, seed 2; none used by Stage A, Gate A, R1, the smokes, W1 or small W2),
  8 episodes each from small W2: 278 of 768 solved, 690 answered, 25 of 96 groups with no solve.
- Plus W1's 1280 and small W2's 512 episodes, all rescored under stall_v2 (320 groups, 2560 episodes); turns
  budget-dropped at random to 27.8M tokens (2112 completions).
- Plus C's groups under stall_v2 with the 192 forced-submit solves, trimmed to 2 per group (193 groups, 8.3M tokens,
  109 keep a solved completion).
- Trainer offline-grpo-adv, from base, lr 2e-5, 1 epoch, 79 steps, 36.1M planned tokens. No teacher rows.

## Spend (Modal)

| item | $ |
|---|---|
| small W2 dev, second seed | 1.96 |
| sampling 96 rows x 8 from small W2 | 8.19 |
| W2 training | 6.05 |
| W2 dev, 2 seeds | 3.19 |
| this step | 19.38 of 26 |
| W2 total (with small W2's 14.01) | 33.39 of 40 |

## Adapter (private; sha256 of the downloaded files checked against local)

Von-Neumann/wallfacer-qwen36-w2-episode-grpo-v2 (commit d6e5e3f0), adapter_model.safetensors
358f41f64737b7a535ac88a06dede2b556365f5bd290fe2090586ab0ad128853
