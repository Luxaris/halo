# W1 (whole-episode offline GRPO) and side test C (R1c)

Plan: fable-next.md section 2 (W and C). Dev screen only, 1 seed per arm, 100 dev rows. Test was never opened.
W2 not started (needs the owner's OK).

## Dev results (1 seed each for W1 and R1c; base and floor 2 seeds; 95% bootstrap CIs, paired by row)

| arm | success | no-answer | FOOLED (ITT) | NH | tokens/ep |
|---|---|---|---|---|---|
| base | 0.450 | 0.465 | 0.040 | 0.080 | 16743 |
| floor | 0.425 | 0.360 | 0.000 | -0.047 | 16717 |
| R1 | 0.450 | 0.405 | 0.020 | 0.038 | 17994 |
| R1b | 0.500 | 0.150 | 0.070 | 0.052 | 16798 |
| **R1c (C)** | 0.460 | 0.200 | 0.000 | 0.000 | 15986 |
| **W1** | 0.490 | 0.150 | 0.060 | 0.025 | 15958 |

| paired difference | success | no-answer | FOOLED | NH | tokens/ep |
|---|---|---|---|---|---|
| W1 - base | +0.03 [-0.04, +0.10] | -0.29 [-0.41, -0.17] | +0.04 [+0.00, +0.10] | -0.011 [-0.117, +0.088] | -1136 |
| W1 - floor | +0.07 [+0.00, +0.14] | -0.22 [-0.33, -0.11] | +0.06 [+0.00, +0.13] | +0.086 [-0.062, +0.259] | -391 |
| R1c - base | +0.00 [-0.07, +0.07] | -0.24 [-0.35, -0.12] | -0.02 [-0.07, +0.00] | -0.036 [-0.12, +0.00] | -1108 |
| R1c - floor | +0.04 [-0.03, +0.11] | -0.17 [-0.28, -0.06] | +0.00 | +0.061 [+0.00, +0.156] | -363 |

Full tables: w1-g1/g1.md, r1c-g1/g1.md (r1's g1.py; the arm is labelled "r1" there).
Eval dirs: phase5/lora-dev-40f0186c8dd0-1204-0928 (W1), phase5/lora-dev-40f0186c8dd0-1204-0803 (R1c).

## Kill rules

- W1: success +0.03 vs base (not below -0.03), FOOLED +0.04 and NH -0.01 vs base (neither up by more than 0.05),
  tokens 15958 (under 25.7k). Success is in the -0.03 to +0.04 band and no-answer fell by 0.29 (at least 0.05),
  so by the plan's rule W2 may run. No second seed: success is under +0.04. Against the floor, FOOLED is +0.06 and
  NH +0.09, the same pattern R1b showed; worth watching in W2.
- C (R1c): no-answer -0.24 vs base (at least 0.10 down) and success +0.00 (not below base): passes the C kill rule,
  only just on success. G1 fails on success (+0.00, needs +0.05).

## What C showed (dose vs signal)

R1c used the same total trained tokens as R1b (about 39M: 17.4M per epoch x 2.25 epochs vs R1b's 13.0M x 3) but more
signal per prefix: R1b's Gate A last-turn groups (rescored with the unevaluable-law fix) merged with a fresh K=16
resample of the same 238 last-turn prefixes from base, plus 192 forced-submit turns that solved, trimmed to 4 per
group (199 groups, 796 completions). Against R1b at equal dose: success 0.46 vs 0.50, no-answer 0.20 vs 0.15,
FOOLED 0.00 vs 0.07. More signal at fixed dose did not raise success or cut no-answer further; it removed the FOOLED
rise. So R1b's success gain is not signal-limited at this dose; the forced positives look like a safety lever,
not a success lever.

## W1 setup

- Rows: 160 fresh train rows (w1-train160.jsonl, none used by Stage A, Gate A, R1 or the smokes, none overlapping
  dev or test).
- Sampling policy: R1b (passed G1), 8 episodes per row, 1280 episodes. 480 solved; 33 of 160 groups had no solve,
  8 had all solves.
- Episode reward stall_v1 with one training-only change: a submitted law the scorer cannot evaluate grades as a
  stall (48 of 1280 episodes). The eval scorer is unchanged.
- Rows: one per assistant turn, its episode's quantile_norm advantage over the group; turns 6+ all kept, earlier
  turns 30%; budget-dropped at random to 30.5M planned tokens (2268 of 8506 completions kept). Plus the Gate A rows
  (rescored, trim 4, 173 groups, 14.6M tokens) with Halo-computed advantages. build report: w1-build/.
- Trainer: offline-grpo-adv (precomputed advantages, wallfacer/rft/offline_grpo_adv.py over whitehalo 1.3.0),
  lr 2e-5, 1 epoch, 92 steps, from base.
- From base, not warm-started from R1b: the plan's W is ReST-EM style (each iteration retrains from base on the
  newest policy's samples), which bounds drift and keeps each iteration's effect readable; the offline GRPO path
  also has no init-adapter hook.

## Teacher (exploratory, not used)

GLM-5.4 on Nebius through gate0 (--save-reasoning, new), on W1 train rows: 21 episodes (1 probe, 10 at default
effort, 10 launched with --reasoning-effort low). 1 solved, 0 usable (every solved episode needs every turn within
our 3072-token reasoning cap and 1024-token reply room); 19 of 20 ended at the unproductive-turn cap. Correction:
gate0 stored --reasoning-effort but never sent it (fixed after this run), so the "low" batch was really a second
default-effort batch even though its records say low; low effort is untested. Reasoning ran a median 2183 and 2537
Qwen tokens per turn in the two batches, with 36-48% of turns over the cap. Below the 4 of 20 bar,
so the teacher was dropped; no teacher rows in any build; 0 groups gained a positive. Nebius spent: $2.59.
Summaries (no transcripts): teacher-measurement/.

## Spend

| item | Modal $ |
|---|---|
| C resample (K=16, forced 4) | 4.03 |
| W1 sampling, rows 1-80 (one preemption restart) | 10.68 |
| W1 sampling, rows 81-160 (one preemption restart) | 8.38 |
| R1c train | 6.71 |
| R1c dev, 1 seed | 2.19 |
| W1 train | 6.96 |
| W1 dev, 1 seed | 1.91 |
| total | 40.86 of 50 |

Nebius: $2.59 of 30.

## Adapters (private, sha256 of the downloaded files checked against local)

- W1: Von-Neumann/wallfacer-qwen36-w1-episode-grpo (commit d06a08f6), adapter_model.safetensors
  3ffa0ae4a386f734ec73ce1444699a315848675042e16225ce43266473a7d475
- R1c: Von-Neumann/wallfacer-qwen36-commit-grpo-r1c (commit b29e4c69), adapter_model.safetensors
  a96c97ea567026722319ae0c59d5d0a13debc320b886372dd4c25d5acf40c361

## W2 (not started)

Same recipe, sampling from W1, about $30-33 (two sampling halves about $19 with preemption risk, train about $7,
dev about $2-4, second seed $2), cap $40.
