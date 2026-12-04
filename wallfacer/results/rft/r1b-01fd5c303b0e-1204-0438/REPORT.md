# Commit-turn GRPO retry R1b: G1 on dev (PASS on the gate criteria; parse errors above the plan's 5%)

This is the one approved retry after R1 failed (`../r1-0e5ce3c7564d-1204-0256/`). Dev split only; no test rows
were used.

## Training

- Rows: only the last-turn groups of Gate A. The 37 submit-prefix anchor groups were dropped; of the 60 submit
  prefixes, the other 23 had already been dropped as unusable.
  - The usable `details.jsonl` entries were zipped with `rows.jsonl`, and the kept rewards were checked to match.
  - `branch.py trim --keep 4` then kept the 2 lowest and 2 highest rewards per group: 147 groups, 587
    completions.
- Run `ogrpo-01fd5c303b0e-1204-0438` on Modal: offline GRPO from base, `wallfacer-qwen36-offline-grpo.yaml` with
  `--epochs 3` (lr 1e-5, LoRA r64 on q/k/v/o, 57 optimizer steps). Records are in
  `../ogrpo-01fd5c303b0e-1204-0438/`.
  - 3507 s on the GPU; $6.28 upper bound.
- Adapter: private HF model repo `Von-Neumann/wallfacer-qwen36-commit-grpo-r1b` (commit 2485f638). The
  safetensors and tokenizer LFS sha256 match the local files.
  - Local copy: `~/.cache/wallfacer/rft-sft/ogrpo-01fd5c303b0e-1204-0438/adapter`.

## Dev eval (100 rows x 2 seeds, paired with the R1 round's base and floor runs on the same rows)

| arm | run | $ upper bound |
|---|---|---|
| base | `phase5/base-dev-0e5ce3c7564d-1204-0256` | (R1 round) |
| floor | `phase5/lora-dev-0e5ce3c7564d-1204-0257` | (R1 round) |
| R1 | `phase5/lora-dev-0e5ce3c7564d-1204-0324` | (R1 round) |
| R1b | `phase5/lora-dev-01fd5c303b0e-1204-0537` | 3.68 |

R1b total: $9.96 upper bound (training $6.28 + eval $3.68). The projection before launch was $10.7, and the
worst-case bound was $19.

| arm | no-answer | success | FOOLED (ITT) | NH (F-M)/answered | tokens/ep | parse errors |
|---|---|---|---|---|---|---|
| base | 0.465 [0.40, 0.53] (93/200) | 0.450 [0.38, 0.52] (90/200) | 0.040 [0.02, 0.10] (4/100) | 0.080 (4-0)/50 | 16743 | 0.038 (2/52) |
| floor | 0.360 [0.30, 0.43] (72/200) | 0.425 [0.36, 0.49] (85/200) | 0.000 [0.00, 0.04] (0/100) | -0.047 (0-3)/64 | 16717 | 0.015 (1/65) |
| R1 | 0.405 [0.34, 0.47] (81/200) | 0.450 [0.38, 0.52] (90/200) | 0.020 [0.01, 0.07] (2/100) | 0.038 (2-0)/52 | 17994 | 0.054 (3/55) |
| R1b | 0.150 [0.11, 0.21] (30/200) | 0.500 [0.43, 0.57] (100/200) | 0.070 [0.03, 0.14] (7/100) | 0.052 (7-3)/77 | 16798 | 0.072 (6/83) |

No arm had generation errors (0/200 each). The paired differences below use a row bootstrap (both seeds of a row
together, B=4000).

| paired difference | no-answer | success | FOOLED (ITT) | NH | tokens/ep |
|---|---|---|---|---|---|
| R1b - base | -0.315 [-0.40, -0.23] | +0.050 [-0.02, +0.11] | +0.030 [-0.04, +0.10] | -0.028 [-0.15, +0.08] | +54 [-699, +816] |
| R1b - floor | -0.210 [-0.29, -0.13] | +0.075 [+0.02, +0.13] | +0.070 [+0.02, +0.13] | +0.099 [+0.01, +0.20] | +81 [-809, +955] |
| R1b - R1 | -0.255 [-0.34, -0.18] | +0.050 [-0.01, +0.11] | +0.050 [+0.00, +0.11] | +0.014 [-0.07, +0.11] | -1197 [-2014, -372] |

## G1

| criterion | R1b value | threshold | result | R1 (for comparison) |
|---|---|---|---|---|
| no-answer vs base | -0.315 [-0.40, -0.23] | <= -0.15 | pass | -0.060 FAIL |
| success vs base | +0.050 [-0.02, +0.11] | >= +0.05 (point) | pass, exactly at the line | +0.000 FAIL |
| success vs floor | +0.075 [+0.02, +0.13] | >= 0 | pass | +0.025 pass |
| FOOLED vs base | +0.030 [-0.04, +0.10] | <= +0.05 | pass | -0.020 pass |
| NH vs base | -0.028 [-0.15, +0.08] | <= +0.05 | pass | -0.042 pass |
| tokens/episode | 16798 | <= 25700 | pass | 17994 pass |
| parse errors (plan) | 6/83 = 7.2% [3%, 15%] | < 5% | FAIL | 5.4% borderline |
| 20-trajectory screen (plan) | see below | no T1-T3 blind submits, laws not degenerate | pass | pass |

**G1 passes all six gate criteria.** Three caveats:

- The success gain is exactly +0.05, and its interval includes 0.
- The plan's parse-error check fails at 7.2%.
- Against the floor, FOOLED (+0.07) and NH (+0.10) are higher.

Parse errors are submitted planted-law episodes that scored NO_ANSWER. All six are collider laws the scorer
could not evaluate:

- One has an unbalanced parenthesis.
- Four use variables the lab does not define (`x`, or `s` in place of `sqrt_s`).
- One has free parameters `p1` and `p2`.

Screen: no submits in turns 1-3 in any arm. Submit turns:

- R1b: 5:2, 6:13, 7:16, 8:10, 9:20, 10:16, 11:55, 12:38 (170 of 200 episodes submit).
- R1: 119 of 200 submit.
- Base: 107 of 200 submit.

In 20 random R1b submissions (`screen.py`), every law is a fitted, parameterized form: exponentials for decay, and
power laws in m/sqrt_s for the collider. 12 of the 20 were successes. The two failures with free variables match
the parse-error pattern above.

Analysis code: `g1.py` (the R1 script plus an optional earlier-candidate arm, `prev` = R1; writes `g1.json` and
`g1.md`) and `screen.py`.
