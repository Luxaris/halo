# Current candidate: small W2

Locked 2026-12-04 on the owner's approval. Chosen on dev only; the test split has not been opened for it.

- Adapter: Von-Neumann/wallfacer-qwen36-w2s-episode-grpo-v2 (private, HF commit f2318da1), LoRA on
  Qwen/Qwen3.6-35B-A3B. Local copy: ~/.cache/wallfacer/rft-sft/wgrpo-369c04f84910-1204-1221/adapter.
- Recipe: whole-episode offline GRPO with the stall_v2 training reward, trained from base (lr 2e-5, 1 epoch) on
  W1's and its own policy's episodes plus side test C's forced-submit groups. Details:
  w2s-369c04f84910-1204-1221/REPORT.md.

## Dev (2 seeds x 100 rows; 95% bootstrap CIs paired by row)

| arm | success | no-answer | right when answering | FOOLED (ITT) | NH | tokens/ep |
|---|---|---|---|---|---|---|
| base | 0.450 | 0.465 | 0.841 | 0.040 | 0.080 | 16743 |
| floor | 0.425 | 0.360 | 0.664 | 0.000 | -0.047 | 16717 |
| small W2 | 0.510 | 0.115 | 0.576 | 0.040 | 0.024 | 16043 |

vs base: success +0.06 [+0.00, +0.12], no-answer -0.35 [-0.435, -0.27], FOOLED +0.00 [-0.05, +0.05],
NH -0.056 [-0.16, +0.04]. vs floor: success +0.085 [+0.03, +0.14], FOOLED +0.04 [+0.01, +0.08].
G1 passes. Records: phase5/lora-dev-369c04f84910-1204-1320 (seed 1) and lora-dev-e297dae0414d-1204-1345 (seed 2);
table w2-faf4ff3fd9c8-1204-1518/w2s-2seed-g1/g1.md.

## sha256 (HF download checked against the local files)

| file | sha256 |
|---|---|
| adapter_model.safetensors | fb9720023f82a665eab124a0e70644b761f21c27d9e7b0baf41b81a807041021 |
| adapter_config.json | 3c10b4a762a0bf5f97adc93155f1c4a8dffdec92065fe48326d8129d0d4e8338 |
| chat_template.jinja | 3eb1825a41bcf095ab6e5702544d83904f867bd42f8c50321f8ba07071c548dd |
| tokenizer.json | a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f |
| tokenizer_config.json | 033839d8bb7e4da09ba1449c0723851fb2ff2af9ced2373332bae0ffd5e73231 |
