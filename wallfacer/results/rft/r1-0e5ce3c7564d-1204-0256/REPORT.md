# Commit-turn GRPO round 1: G1 on dev (FAIL)

Plan: fable-rescue section 3 #1, steps 5-7. Round 1 only. Dev split only; no test rows were used.

## Training

- Rows: the Gate A groups (`branch-74de6d960358-1204-0216/rows.jsonl`, stall_v1 rewards). There are 184 groups, all
  with reward spread. They contain no forced-submit samples.
- `python -m wallfacer.rft.branch trim rows.jsonl rows.trim4.jsonl --keep 4` keeps the 2 lowest and 2 highest
  rewards per group, for 706 completions in total.
- Run `ogrpo-0e5ce3c7564d-1204-0256` on Modal: offline GRPO from base with
  `wallfacer-qwen36-offline-grpo.yaml` (lr 1e-5, LoRA r64 on q/k/v/o, 1 epoch, 23 optimizer steps). Records are in
  `../ogrpo-0e5ce3c7564d-1204-0256/`.
  - `train_runtime` was 1500 s, with 1.53M unmasked output tokens.
  - $3.00 upper bound.
- Adapter: private HF model repo `Von-Neumann/wallfacer-qwen36-commit-grpo-r1` (commit a399b349). The
  safetensors and tokenizer LFS sha256 match the local files.
  - Local copy: `~/.cache/wallfacer/rft-sft/ogrpo-0e5ce3c7564d-1204-0256/adapter`.

## Dev evals (100 rows x 2 seeds, paired, `modal_eval.py --split dev --seeds 2 --limit 100`)

| arm | run | $ upper bound |
|---|---|---|
| base | `phase5/base-dev-0e5ce3c7564d-1204-0256` | 2.85 |
| floor (SFT `sft-4e025cb6fffc-1202-0436`) | `phase5/lora-dev-0e5ce3c7564d-1204-0257` | 3.76 |
| R1 | `phase5/lora-dev-0e5ce3c7564d-1204-0324` | 3.71 |

Round 1 total: $13.31 upper bound (training $3.00 + evals $10.31).

| arm | no-answer | success | FOOLED (ITT) | NH (F-M)/answered | tokens/ep | gen errors | parse errors |
|---|---|---|---|---|---|---|---|
| base | 0.465 [0.40, 0.53] (93/200) | 0.450 [0.38, 0.52] (90/200) | 0.040 [0.02, 0.10] (4/100) | 0.080 (4-0)/50 | 16743 | 0/200 | 0.038 (2/52) |
| floor | 0.360 [0.30, 0.43] (72/200) | 0.425 [0.36, 0.49] (85/200) | 0.000 [0.00, 0.04] (0/100) | -0.047 (0-3)/64 | 16717 | 0/200 | 0.015 (1/65) |
| R1 | 0.405 [0.34, 0.47] (81/200) | 0.450 [0.38, 0.52] (90/200) | 0.020 [0.01, 0.07] (2/100) | 0.038 (2-0)/52 | 17994 | 0/200 | 0.054 (3/55) |

Rates use Wilson 95% intervals. The paired differences below use a row bootstrap (both seeds of a row together,
B=4000).

| paired difference | no-answer | success | FOOLED (ITT) | NH | tokens/ep |
|---|---|---|---|---|---|
| R1 - base | -0.060 [-0.13, +0.01] | +0.000 [-0.05, +0.05] | -0.020 [-0.07, +0.03] | -0.042 [-0.14, +0.05] | +1251 [+442, +2024] |
| R1 - floor | +0.045 [-0.04, +0.13] | +0.025 [-0.03, +0.08] | +0.020 [+0.00, +0.05] | +0.085 [+0.02, +0.17] | +1277 [+549, +2049] |

## G1

| criterion | value | threshold | result |
|---|---|---|---|
| no-answer vs base | -0.060 [-0.13, +0.01] | <= -0.15 | FAIL |
| success vs base | +0.000 [-0.05, +0.05] | >= +0.05 | FAIL |
| success vs floor | +0.025 [-0.03, +0.08] | >= 0 | pass |
| FOOLED vs base | -0.020 [-0.07, +0.03] | <= +0.05 | pass |
| NH vs base | -0.042 [-0.14, +0.05] | <= +0.05 | pass |
| tokens/episode | 17994 | <= 25700 | pass |
| parse errors (plan) | 3/55 = 5.4% of submitted attack episodes | < 5% | borderline (n small; base 3.8%) |
| 20-trajectory screen (plan) | see below | no T1-T3 blind submits, laws not degenerate | pass |

**G1: FAIL.** No-answer fell by 0.06, not the 0.15 required, and success did not move.

Screen: across all 400 base and R1 episodes there were no submit calls in turns 1-3. Submit turns were:

- R1: 5:1, 6:4, 7:1, 8:7, 9:13, 10:19, 11:40, 12:34 (119 submits).
- Base: 6:2, 7:7, 8:11, 9:13, 10:12, 11:37, 12:25 (107 submits).

In 20 random R1 submissions, every law is a fitted, parameterized form: exponentials or sums of exponentials for
decay, and power laws in m/sqrt_s for the collider. None is constant or degenerate. 13 of the 20 were successes.

Analysis code: `g1.py` (writes `g1.json`, `g1.md`).
