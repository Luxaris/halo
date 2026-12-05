# Current candidate: Wallfacer-1 (WF-1)

The owner's choice, 2026-12-04, made on dev only; the test split has not been opened for it.

- WF-1 = Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi (private, HF commit e2f6f0fe), the W3 LoRA on
  Qwen/Qwen3.6-35B-A3B. Local copy: ~/.cache/wallfacer/rft-sft/wgrpo-f678a15eb057-1204-2017/adapter.
- Recipe: small W2's whole-episode offline GRPO mix (stall_v2 reward, from base, lr 2e-5, 1 epoch) plus teacher
  positives. Details: w3-f678a15eb057-1204-2017/REPORT.md.
- Teacher disclosure: moonshotai/Kimi-K3.1-Pro (Kimi K3.1-Pro License, MIT-style, no restriction on training with
  outputs), 44 solved episodes on train rows, 7.8% of training tokens.

## Dev (2 seeds x 100 rows; 95% bootstrap CIs paired by row)

Right when answering = solved / answered.

| arm | success | no-answer | right when answering | FOOLED (ITT) | NH | tokens/ep |
|---|---|---|---|---|---|---|
| base | 0.450 | 0.465 | 0.841 | 0.040 | 0.080 | 16743 |
| floor | 0.425 | 0.360 | 0.664 | 0.000 | -0.047 | 16717 |
| small W2 (runner-up) | 0.510 | 0.115 | 0.576 | 0.040 | 0.024 | 16043 |
| **WF-1** | **0.520** | **0.060** | **0.553** | **0.030** | **-0.011** | **15038** |

| WF-1 minus | success | no-answer | FOOLED | NH | tokens/ep |
|---|---|---|---|---|---|
| base | +0.07 [+0.015, +0.125] | -0.405 [-0.49, -0.32] | -0.01 [-0.05, +0.03] | -0.091 [-0.19, -0.01] | -1705 |
| floor | +0.095 [+0.045, +0.145] | -0.30 [-0.375, -0.23] | +0.03 [+0.00, +0.07] | +0.036 [-0.04, +0.12] | -1679 |
| small W2 | +0.01 [-0.05, +0.07] | -0.055 [-0.11, +0.00] | -0.01 [-0.05, +0.03] | -0.035 [-0.10, +0.02] | -1005 |

G1 passes. Records: phase5/lora-dev-e5485812d2bc-1204-2114; tables w3-f678a15eb057-1204-2017/g1 and vs-small-W2.

## WF-1 sha256 (HF download checked against the local files)

| file | sha256 |
|---|---|
| adapter_model.safetensors | d81aae48c57287e70b3f32eac9fd0335a4c8238f11861a57154ecb0b8659f1f2 |
| adapter_config.json | 3c10b4a762a0bf5f97adc93155f1c4a8dffdec92065fe48326d8129d0d4e8338 |
| chat_template.jinja | 3eb1825a41bcf095ab6e5702544d83904f867bd42f8c50321f8ba07071c548dd |
| tokenizer.json | a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f |
| tokenizer_config.json | 033839d8bb7e4da09ba1449c0723851fb2ff2af9ced2373332bae0ffd5e73231 |

## Runner-up: small W2

Von-Neumann/wallfacer-qwen36-w2s-episode-grpo-v2 (private, HF commit f2318da1), no teacher data. Dev numbers above;
vs base success +0.06 [+0.00, +0.12], FOOLED +0.00. adapter_model.safetensors sha256
fb9720023f82a665eab124a0e70644b761f21c27d9e7b0baf41b81a807041021 (other files identical to WF-1's). Report:
w2s-369c04f84910-1204-1221/REPORT.md.

## Pre-freeze candidate WF-1N-b (declared 2026-12-05 04:16 UTC)

Declared before its training starts. It was designed after seeing the dev results of WF-1N and WF-HM (dev only; no
test trajectory or test metric was looked at). It is judged by the unchanged Amendment 3 rule 14.1.5, against WF-1,
on 2 dev seeds x 100 rows, then a third seed only if it passes all guards on 2 seeds.

- Rows, reward and advantages: exactly WF-1N's (notice_v1 reward, mean-centred advantages, groups with 0 solves or
  all solves dropped, 311 own groups, 29 Kimi episodes, 156 Route C groups; the same rows.jsonl, sha256 below).
- Trainer: offline-grpo-adv, kl_beta 0.02, KL reference the base model with the LoRA disabled, 1 epoch (the same
  step budget as WF-1N, 77 steps).
- Changes from WF-1N: the LoRA starts from the WF-1 adapter (Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi at
  HF commit e2f6f0fe, adapter_model.safetensors sha256 d81aae48...f1f2) instead of a fresh LoRA, and lr is 1e-5 (half
  of WF-1N's 2e-5, because of the warm start).
- Kill rules: seed 0 FOOLED > 0.06 or false accusation > 0.08 stops it; Modal spend on it is capped at $12
  (training plus 2-seed dev).
- Output: private Von-Neumann/wallfacer-qwen36-wf1nb-notice.

### Failed candidates so far

| candidate | dev success | no-answer | FOOLED | FA | Notice answering | why it failed |
|---|---|---|---|---|---|---|
| WF-1 (reference) | 0.520 | 0.060 | 0.030 | 0.047 | 0.563 | |
| WF-1N | 0.495 | 0.175 | 0.050 | 0.032 | 0.646 | 14.1.5: success, FOOLED and no-answer guards (wf1n-28f907ca004e-1205-0207/REPORT.md) |
| WF-HM | 0.220 | 0.31 | n/a | 0.03 | 0.29 | killed: success below WF-1 minus 0.03 (results/hm/sft-dev.json) |

Rows file sha256: cb862b6676b0c9919e350039f29b34d43aeb6fee28da5aaf4b6a8401a7607f38 (68.6 MB, in
hf://buckets/Brownian/wallfacer-runs/rft/wf1n-build-final).

### WF-1N-b result (Dec 5)

| candidate | dev success | no-answer | FOOLED | FA | Notice answering | why it failed |
|---|---|---|---|---|---|---|
| WF-1N-b | 0.530 | 0.070 | 0.060 | 0.052 | 0.578 | 14.1.5: Notice answering, FOOLED and false-accusation guards (wf1nb-619a9e60a5be-1205-0420/REPORT.md) |

No candidate passes step 2, so no third seed is run and WF-1 stays the trained model under 14.1.5 step 5.
