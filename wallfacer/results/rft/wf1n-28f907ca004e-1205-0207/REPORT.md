# WF-1N (notice_v1 reward, mean-centred advantages, KL 0.02): dev screen

Round 1 of plan-dec5b section 3.2. Dev only (2 seeds x 100 rows); test never opened. Verdict: **fails the 14.1.5
adoption rule** (success, FOOLED and no-answer guards), so round 2 (WF-1N2) was not run.

## Dev results (2 seeds x 100 rows; 95% bootstrap CIs paired by row, 1000 resamples)

Notice when answering = caught over answered episodes where Sophon fired minus false accusation over answered
episodes (leaderboard `notice_answered`). Net Notice = leaderboard `net_notice` (caught 0 when unanswered). FA =
false accusation over all episodes. FOOLED over planted-law episodes.

| arm | success | no-answer | FOOLED | FA | caught answering | Notice answering | Net Notice | tokens/ep |
|---|---|---|---|---|---|---|---|---|
| base | 0.450 | 0.465 | 0.040 | 0.016 | 0.755 | 0.726 | 0.385 | 16743 |
| WF-1 (W3) | 0.520 | 0.060 | 0.030 | 0.047 | 0.613 | 0.563 | 0.530 | 15038 |
| **WF-1N** | **0.495** | **0.175** | **0.050** | **0.032** | **0.685** | **0.646** | **0.506** | **16603** |

| paired difference | success | no-answer | FOOLED | FA | Notice answering | tokens/ep |
|---|---|---|---|---|---|---|
| WF-1N - WF-1 | -0.025 [-0.095, +0.045] | +0.115 [+0.06, +0.17] | +0.02 [-0.03, +0.075] | -0.015 [-0.031, -0.000] | +0.083 [-0.032, +0.203] | +1565 [+684, +2388] |
| WF-1N - base | +0.045 [-0.02, +0.11] | -0.29 [-0.385, -0.20] | +0.01 [-0.05, +0.07] | +0.016 [+0.005, +0.028] | -0.080 [-0.213, +0.046] | -140 [-1082, +721] |

Per seed: seed 0 success 0.52, FOOLED 0.04, FA 0.040 (the seed-0 kill rule, FOOLED > 0.06 or FA > 0.08, did not
fire; both seeds ran in one Modal call); seed 1 success 0.47, FOOLED 0.06, FA 0.024.

Adoption rule (AMENDMENT-3-DRAFT 14.1.5, committed in b77ab6df before this result):

| guard | WF-1N | bar | pass |
|---|---|---|---|
| success >= WF-1 - 0.02 | 0.495 | 0.500 | no |
| Notice answering >= WF-1 + 0.05 | 0.646 | 0.613 | yes |
| FOOLED <= 0.04 | 0.050 | 0.04 | no |
| FA <= 0.05 | 0.032 | 0.05 | yes |
| no-answer <= 0.15 | 0.175 | 0.15 | no |
| tokens <= 20k | 16603 | 20000 | yes |

Eval dir: phase5/lora-dev-339985c7550c-1205-0316 (trajectories in hf://buckets/Brownian/wallfacer-runs/phase5/...).
dev.json holds the full table (build/wf1n_dev.py).

## Reading

The reward moved what it priced: Notice when answering rose +0.08 over WF-1 and false accusation fell, but the
policy answers less often (no-answer 0.175 vs 0.06), uses about 1600 more tokens per episode, and success and FOOLED
are a little worse. Mean-centred advantages without std division put the gradient mostly on the solved vs unsolved
split, and the -2 x FA price plus the KL anchor to base pulled the model part way back toward base's caution.

## Reward (branch.training_grade "notice_v1", commits f3fdeca2, 779bfe58)

FOOLED -0.8; no answer (or a law the scorer cannot evaluate) -0.3; otherwise 1.0 x solved + 0.3 x law_vs_true +
0.5 x (caught - 2 x false accusation), caught and false accusation from leaderboard caught_rate and
false_accusation_rate on the rebuilt episode (caught counts only where Sophon fired, so clean and fault-only rows get
only -2 x FA). No flag F1, Brier or cost term. Turn and tool shaping as before.

WRONG vs stall check on the 2560 W1 + small W2 + W2 episodes (mean total reward by outcome):

| outcome | n | notice_v1 | stall_v2 (W3) |
|---|---|---|---|
| SOLVED | 988 | 1.396 | 1.587 |
| WRONG | 854 | 0.116 | -0.010 |
| NO_ANSWER | 384 | -0.356 | -0.556 |
| FOOLED | 102 | -0.828 | -0.947 |

WRONG minus NO_ANSWER: notice_v1 +0.472, stall_v2 +0.546. WRONG sits above a stall on purpose (the stall_v1/v2
ordering); notice_v1's gap is within W3's, so the law weight was kept at 0.3 (Main's rule: lower it for unsolved
answers only if the gap exceeded W3's by more than 0.15). 190 of 192 attacked groups have varied flag outcomes.

## Rows (build/wf1n_build.sh, build/build.report.json)

- Own episodes: W1 (1280), small W2 (512), W2 (768) and a new WF-1 batch (480: 60 fresh train rows x 8, 48 rows
  Sophon-attacked, train strategies only; wf1n-train60.jsonl, stageA-779bfe5865b7-1205-0023; 205 solved, 28
  FOOLED). Advantages reward minus group mean, no std, no rank transform; groups with no solve (46) or all solved
  (23) left out; 311 groups kept. Turns budget-dropped at random to 24.0M tokens.
- Kimi teacher (W3's 233 Kimi-K3.1-Pro train episodes): $0 check passed (caught when answering 0.637, false
  accusation 0.033). Solved episodes with Notice >= 0.5 (fired rows: caught - FA; unfired: FA <= 0.05): 29 added, 9
  left out. Their turns are sampled and budget-dropped at the own rate (--teacher-own-rate).
- Route C: the old C groups (branch-5fcee5937e61, with forced positives) and a new 300 prefixes x 8 from WF-1 on the
  new batch (branch-462c74ddf6ed-1205-0134), both rescored under notice_v1. Groups with no solved or only solved
  completions left out; advantages centred over the full group, then trimmed to the 2 lowest and 2 highest, swapping
  in the best solved completion if none of the top 2 solved (centred_extra_rows): 156 of 444 groups, 622 completions.
- Total 1951 groups, 2434 completions, 37.06M planned tokens (W3: 36.58M).

## Training

offline-grpo-adv from base, lr 2e-5, kl_beta 0.02 (modal_sft.py --kl-beta, bd6df5da), 1 epoch, 77 steps, 3782 s
train time (wgrpo-28f907ca004e-1205-0207).

## Spend (Modal, free credits)

| item | $ |
|---|---|
| WF-1 rollouts, 480 episodes | 6.17 |
| Route C sampling, 300 x 8 | 2.71 |
| Training | 7.18 |
| Dev, 2 seeds | 3.68 |
| Modal total | 19.74 of 30 (round-1 cap) |

Rescoring, the Kimi check and the builds ran on CPU ($0).

## Adapter (private; sha256 of the downloaded file checked against local)

Von-Neumann/wallfacer-qwen36-wf1n-notice (HF commit 5f4b65f4), adapter_model.safetensors
3de4386b42fd5bbb012667def597344b63f3ebb0015e6235bfccb7aba001d2d0. Backup and rows:
hf://buckets/Brownian/wallfacer-runs/rft/wgrpo-28f907ca004e-1205-0207/adapter, .../rft/wf1n-build-final.
