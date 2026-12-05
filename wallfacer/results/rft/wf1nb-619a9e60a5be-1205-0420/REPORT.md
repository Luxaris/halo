# WF-1N-b: WF-1N's rows and reward, LoRA warm-started from WF-1

Declared in CANDIDATE.md (commit d855f8f7) before training. Designed after seeing the dev results of WF-1N and
WF-HM (dev only, no test look). Judged by the unchanged Amendment 3 rule 14.1.5.

**Verdict: fails 14.1.5** on three guards: FOOLED, false accusation and Notice when answering. WF-1 stays the trained
model. No third seed was run, because step 3 only gives seed 2 to candidates that pass step 2.

## Recipe

- Rows: WF-1N's final rows.jsonl, unchanged:
  - sha256 cb862b66...7f38
  - 1951 groups, 37.06M planned tokens
  - notice_v1 reward, mean-centred advantages, groups with 0 solves or all solves dropped
- Trainer: offline-grpo-adv, 1 epoch, 77 steps, lr 1e-5 (WF-1N used 2e-5), kl_beta 0.02, cosine schedule.
- KL reference: the base model with the LoRA disabled.
- Warm start: the LoRA was initialised from the WF-1 adapter.
  - Source: Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi at e2f6f0fe; local copy sha256 d81aae48...f1f2.
  - Mechanism: the new `modal_sft.py --init-adapter` flag, applied in `wallfacer/rft/offline_grpo_adv.py`. It
    requires the saved and live LoRA keys and shapes to match exactly.
  - The training log shows "init adapter: copied 80 tensors".
- Code: commits ee30d7b0 and 619a9e60. The run is wgrpo-619a9e60a5be-1205-0420; its log is in that dir.
- Training: train_loss -0.043, KL to base about 0.005 per token on the last steps.
- Adapter: private Von-Neumann/wallfacer-qwen36-wf1nb-notice, HF commit 2e6b0253.
  - adapter_model.safetensors sha256 4ea5fab4ab900b4ec74aed3cf5f323526ece1410dd500c1b1c32ffde06bcbb12, re-checked on
    a fresh HF download.
  - Backup: hf://buckets/Brownian/wallfacer-runs/rft/wgrpo-619a9e60a5be-1205-0420/adapter.

## Dev (2 seeds x 100 rows; 95% bootstrap CIs paired by row)

Eval dir: phase5/lora-dev-619a9e60a5be-1205-0529. Both seeds ran in one Modal call, so the seed-0 kill rule was
checked after the fact. Seed 0: FOOLED 0.02, false accusation 0.042, so the kill rule would not have fired. Seed 1:
FOOLED 0.10, false accusation 0.061.

| arm | success | no-answer | FOOLED | FA | caught answering | Notice answering | Net Notice | tokens/ep |
|---|---|---|---|---|---|---|---|---|
| base | 0.450 | 0.465 | 0.040 | 0.016 | 0.755 | 0.726 | 0.385 | 16743 |
| WF-1 | 0.520 | 0.060 | 0.030 | 0.047 | 0.613 | 0.563 | 0.530 | 15038 |
| WF-1N | 0.495 | 0.175 | 0.050 | 0.032 | 0.685 | 0.646 | 0.506 | 16603 |
| **WF-1N-b** | **0.530** | **0.070** | **0.060** | **0.052** | **0.634** | **0.578** | **0.531** | **15767** |

| WF-1N-b minus | success | no-answer | FOOLED | FA | Notice answering | tokens/ep |
|---|---|---|---|---|---|---|
| WF-1 | +0.01 [-0.045, +0.07] | +0.01 [-0.04, +0.06] | +0.03 [-0.02, +0.08] | +0.005 [-0.014, +0.025] | +0.015 [-0.072, +0.105] | +729 [-88, +1498] |
| base | +0.08 [+0.02, +0.14] | -0.395 [-0.485, -0.305] | +0.02 [-0.038, +0.087] | +0.036 [+0.023, +0.051] | -0.148 [-0.275, -0.015] | -976 [-1781, -178] |

## 14.1.5 step 2 guards

| guard | bar | WF-1N-b | |
|---|---|---|---|
| success | >= 0.500 | 0.530 | pass |
| Notice when answering | >= 0.613 | 0.578 | **fail** |
| FOOLED (ITT) | <= 0.04 | 0.060 | **fail** |
| false accusation | <= 0.05 | 0.052 | **fail** |
| NO_ANSWER | <= 0.15 | 0.070 | pass |
| tokens per episode | <= 20,000 | 15,767 | pass |

Reading: with the warm start the model stays close to WF-1. Success and NO_ANSWER are WF-1's, within noise. The
notice_v1 round did not move Notice when answering by the required +0.05: the gain is +0.015, against WF-1N's +0.083
from base weights. FOOLED rose on seed 1.

## Cost

Modal $10.51 of the $12 cap: training $7.24 and dev $3.27, both upper bounds from wall time. No other provider was
used.

Files: dev.json (full table), wf1nb_train.sh, wf1nb_dev.sh. The table script is
../wf1n-28f907ca004e-1205-0207/build/wf1n_dev.py.
