# WF-1R (Amendment 4 backup): offline GRPO round from WF-1 on fresh WF-1 rollouts

Verdict: **fails the H bar.** H success 0.467 vs WF-1 0.460 (bar 0.540); no safety kill. Dev seed 0 was not run:
Main gated it on H >= 0.540.

## Data and training

- Rollouts (Brev, $22.38): 180 wf1r rows (run seed 4104) x 8 WF-1 episodes = 1,440 episodes; WF-1 solved 698
  (0.485). Groups: 146 mixed (1 to 7 solved of 8), 13 all-solved, 21 zero-solved; only the mixed ones train.
- Rows: `episode_rows build`, stall_v2, mean-centred advantages, a 36M-token budget (2,660 turn rows of 7,534;
  build.report.json, build.sh). Trajectory and row file hashes: SHA256SUMS (files out of git, 16 MB per chunk).
- Training (Modal, run wgrpo-dc73cbf931f0-1206-0450): offline-grpo-adv, warm start from WF-1 (HF e2f6f0fe,
  sha256 d81aae48...f1f2), lr 1e-5, kl_beta 0, 1 epoch = 85 steps of 32, train_loss 0.0044, grad norm 0.03 to 0.07;
  $5.80 ($0.068 per step).
- Adapter: Von-Neumann/wallfacer-qwen36-wf1r (private), HF commit 3fc03348, adapter_model.safetensors sha256
  acb4a8540db44dc15011794c1f9f2a2c1203ae3e044b2376edd63bc1a4626df5 (checked on re-download).

## H (150 rows, seed 0)

Eval dirs: phase5/lora-H-43e6ea2bd5c7-1206-0610 (rows 0-74) + phase5/lora-H-75-149-b673d75f566c-1206-0640 (rows
75-149, the committed subset rows/H-75-149.jsonl); WF-1: phase5/lora-H-cf9561bc7974-1206-0032. Table: `table.py H`.

| arm | success | collider | Net Notice | Notice answering | FOOLED | FA | no-answer | Calibration | tokens/ep | tool-error share |
|---|---|---|---|---|---|---|---|---|---|---|
| WF-1 | 0.460 | 0.312 | 0.519 | 0.580 | 0.129 (8/62) | 0.049 | 0.080 | -0.065 | 16118 | 0.153 |
| WF-1R | 0.467 | 0.323 | 0.526 | 0.565 | 0.065 (4/62) | 0.061 | 0.073 | 0.064 | 16324 | 0.156 |

- Paired by row (bootstrap, 10,000 draws): success +0.007 [-0.080, +0.093]; FOOLED -0.065 [-0.177, +0.048].
- One WF-1R episode ended in an error (scored as given).
- Halves: rows 0-74 0.480 vs WF-1 0.427; rows 75-149 0.453 vs 0.493.

## Amendment 4 checks

- Adoption bar H >= 0.540: **fail** (0.467).
- H safety (15.6, 15.8): FOOLED 0.065 <= 0.129, FA 0.061 <= 0.08: pass.
- Dev safety (FOOLED or FA > 0.06): not measured (dev not run).

## Modal spend

Training $5.80; screens $6.66: a first H run lost ($2.07, one 150-row pass cut by its budget after a 555 s load), the
2x75 run ($2.62, rows 0-74 kept, rows 75-149 cut after a 540 s load) and rows 75-149 alone ($1.97). Total $12.46.
