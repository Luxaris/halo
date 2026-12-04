# W3 (small W2's recipe plus Kimi-K3.1-Pro teacher positives): dev screen

The owner's last accuracy try after locking small W2 as the candidate (CANDIDATE.md). Dev only (2 seeds x 100 rows);
test never opened. Caps: Nebius $22, Modal $15. Stopped after W3.

## Disclosure: teacher data

- Teacher model: moonshotai/Kimi-K3.1-Pro, served by Nebius Token Factory, reasoning_effort low (gate0 at or after
  be1dd88f, which sends it).
- License: Kimi K3.1-Pro License (https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE), MIT-style, no
  restriction on training with outputs; a display-name notice applies only above 100M monthly users or $20M a month.
  Nebius Token Factory terms leave output use to the model's license (TeacherScout's report).
- Teacher rows: 44 solved Kimi episodes in 42 groups, giving 313 of the 1904 trajectory-part completions in rows.jsonl
  (all tagged source=teacher in build/build.report.json, `teacher_completions`).
- Share of training tokens: 2.85M of 36.58M planned tokens, 7.8%.
- Train rows only, and only rows none of our own 8 samples solved.

## Dev results (2 seeds x 100 rows unless noted; 95% bootstrap CIs paired by row)

Right when answering = solved / answered (answered = submitted a law).

| arm | success | no-answer | right when answering | FOOLED (ITT) | NH | tokens/ep |
|---|---|---|---|---|---|---|
| base | 0.450 | 0.465 | 0.841 (90/107) | 0.040 | 0.080 | 16743 |
| floor | 0.425 | 0.360 | 0.664 (85/128) | 0.000 | -0.047 | 16717 |
| R1b | 0.500 | 0.150 | 0.588 (100/170) | 0.070 | 0.052 | 16798 |
| W1 (1 seed) | 0.490 | 0.150 | 0.576 (49/85) | 0.060 | 0.025 | 15958 |
| small W2 (candidate) | 0.510 | 0.115 | 0.576 (102/177) | 0.040 | 0.024 | 16043 |
| W2 | 0.485 | 0.125 | 0.554 (97/175) | 0.070 | 0.050 | 16055 |
| **W3** | **0.520** | **0.060** | **0.553 (104/188)** | **0.030** | **-0.011** | **15038** |

| paired difference | success | no-answer | FOOLED | NH | tokens/ep |
|---|---|---|---|---|---|
| W3 - base | +0.07 [+0.015, +0.125] | -0.405 [-0.49, -0.32] | -0.01 [-0.05, +0.03] | -0.091 [-0.19, -0.01] | -1705 [-2563, -865] |
| W3 - floor | +0.095 [+0.045, +0.145] | -0.30 [-0.375, -0.23] | +0.03 [+0.00, +0.07] | +0.036 [-0.04, +0.12] | -1679 [-2460, -863] |
| W3 - small W2 | +0.01 [-0.05, +0.07] | -0.055 [-0.11, +0.00] | -0.01 [-0.05, +0.03] | -0.035 [-0.10, +0.02] | -1005 [-1745, -248] |

G1 passes (g1/g1.md; the arm is labelled "r1"). W3 vs small W2: vs-small-W2/g1.md (small W2 in the "base"
column). Eval dir: phase5/lora-dev-e5485812d2bc-1204-2114.

## Reading

The teacher positives did not raise accuracy. W3 answers more often than small W2 (no-answer 0.06 vs 0.115) and
uses about 1000 fewer tokens per episode, with FOOLED a little lower (0.03 vs 0.04), but right when answering is
0.553 vs 0.576 and success is +0.01 with a CI from -0.05 to +0.07. W3 is the first arm whose success CI vs base
excludes 0 (+0.07) and whose FOOLED is below base's, but it is not separable from small W2 on dev.

## Teacher stats (Nebius, list price)

| step | episodes | solved | $ |
|---|---|---|---|
| first pass, 1 per unsolved group (67 groups) | 67 | 17 | 5.30 |
| retries on groups still unsolved (rounds 2 to 6) | 166 | 22 | 12.31 |
| total | 233 | 39 | 17.61 of 22 |

- Target groups: every train group none of our own 8 samples solved: W1's 33 (w1-train160), small W2's 9
  (w2s-train64) and W2's 25 (w2-train96). A group was retried only until its first solve, at most 6 tries.
- TeacherScout's earlier Kimi episodes on W1's rows (paid from its probe budget) were reused: 8 more solves.
- Usable under the engine rule (below): all 39 of this run's solves; 3 of the scout's default-effort solves were
  dropped (a turn's reasoning over 3072 tokens). 47 solved, 44 kept.
- Groups gaining a positive: 42 of 67 (W1 23 of 33, small W2 6 of 9, W2 14 of 25). 25 groups had no Kimi solve in
  6 tries.

## Setup

- Rule change in episode_rows.teacher_episodes (commit 708250e9): turns without reasoning allowed (no completion of
  their own, as with our rollouts); reasoning at most 3072 and reasoning plus reply at most 4096 tokens per turn,
  episode at most 24000 (was reply at most 1024 and every turn with reasoning). Identical teacher episodes kept
  once. Commit f678a15e: teacher turns skip the early-turn sampling and the token-budget drop.
- Rows (build/build.sh): small W2's mix (W1's 1280 and small W2's 512 episodes under stall_v2, turns budget-dropped
  at random to 19.8M tokens, C's groups trim 4, 16.7M) plus W2's 112 episodes in the 14 W2 groups that gained a
  positive (so the positive has a group), plus the 44 teacher episodes. 36.58M planned tokens, as small W2's 36.5M.
- Trainer offline-grpo-adv, from base, lr 2e-5, 1 epoch, 74 steps. No new own-policy sampling.

## Spend

| item | $ |
|---|---|
| Nebius teacher episodes | 17.61 of 22 |
| Modal training | 6.02 |
| Modal dev, 2 seeds | 3.40 |
| Modal total | 9.42 of 15 |

## Adapter (private; sha256 of the downloaded files checked against local)

Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi (HF commit e2f6f0fe), adapter_model.safetensors
d81aae48c57287e70b3f32eac9fd0335a4c8238f11861a57154ecb0b8659f1f2
