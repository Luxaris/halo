# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.6-35B-A3B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, baseten, white-circle
- Team lead: @Luxaris
- Branch of the public fork that holds the final code: work

## What changed and why

Wallfacer is a new Halo environment (`wallfacer/env.py`, run through Halo's `eval_env`) in which a model works as an
experimental scientist: it runs experiments on a simulated lab through tool calls, analyses the readings in a Python
sandbox and submits the law that maps the inputs to the response. Some labs are adversarially corrupted (a biased
instrument, a decoy factor, a mole that plants a false law), so the agent has to notice when its data lies. We
post-trained Qwen/Qwen3.6-35B-A3B with a rank-64 attention LoRA
([Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi](https://huggingface.co/Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi))
using Halo's offline GRPO trainer, with per-turn advantages taken from whole scored episodes
(`wallfacer/rft/episode_rows.py`, and `wallfacer/rft/offline_grpo_adv.py`, which patches Halo's row tokenizer at
runtime). The rows are train-split episodes of the model's own rollouts plus 44 solved episodes from Kimi K3.1-Pro as a
teacher. Halo's trainers and eval code are unchanged; the work lives under `wallfacer/`.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->
**Panel T success (`finetune.eval_command`, 200 rows, 3 seeds): base 0.162, ours 0.315**, paired difference
+0.153, 95% CI [+0.102, +0.207] (paired row-cluster bootstrap, 10,000 draws). Unit: fraction of rows solved
(success@1). Conditions: Qwen/Qwen3.6-35B-A3B and the adapter served side by side by one pinned vLLM 0.32.0 server
on 1 H200 (Brev, Dec 10 2026), max-model-len 32768, sampling from `wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml`,
eval seeds 0, 1, 2, training seed 0, 3 repeats per side. Numbers from
`wallfacer/results/test-chain/analysis/{T,T2,F,contamination}.md` and `summary.json`; looks in
`wallfacer/results/test-chain/LOOKS.md`.

- Panel T success per seed: 0.165 / 0.165 / 0.155 (base), 0.325 / 0.305 / 0.315 (ours); pass^3 0.020 vs 0.090.
- T2, confirmatory, fixed sequence: C1 solved under attack 0.136 vs 0.287 (**PASS**, 5th percentile of the
  difference +0.109); C3 success 0.138 vs 0.318 (**PASS**, 5th percentile +0.143).
- Panel T no-submission share 0.537 vs 0.082; generated tokens per episode 18,366 vs 16,505.
- Costs of the change, stated as plainly: Panel T NH 0.012 vs 0.051 (the H1-style test does not hold); ITT FOOLED
  share 0.031 vs 0.085; false accusation 0.019 vs 0.055; T2 Notice when answering 0.604 vs 0.490; T2 Calibration
  over all episodes -0.294 vs -0.455.
- T2 Net Notice 0.264 vs 0.442, Truth Under Fire 0.243 vs 0.479, Recovery 0.126 vs 0.262.
- Panel F (50 unidentifiable rows): ITT FOOLED share 0.280 vs 0.680, because we answer 96% of rows against 38%;
  NH 0.737 vs 0.767.
- Contamination check: no flag (hidden reserve success 0.130 vs 0.350).

Ours nearly doubles success by answering and solving far more; it is not more resistant per answer, and it is
fooled more often in absolute terms.

## How to reproduce

```bash
PYTHONPATH=. torchrun --nproc_per_node=1 wallfacer/rft/offline_grpo_adv.py wallfacer/configs/wallfacer-qwen36-w3-grpo.yaml
```

One H200. `run.minutes` is 90, an estimate for Halo's stock training image from an empty cache, not a measured run:
74 steps at the last measured stock-image step time (56 s, about 69 minutes), plus the slower first steps, about 3
minutes from start to the first step, and the model download (about 70 GB), which no run measured. The only full
measured run is 3,376 s (57 minutes) of trainer time for the 74 steps on Modal with a warm cache and TileLang
installed (about 46 s per step). The config reads the training rows from
[Von-Neumann/wallfacer-qwen36-w3-grpo-rows](https://huggingface.co/datasets/Von-Neumann/wallfacer-qwen36-w3-grpo-rows)
(built by `wallfacer/rft/episode_rows.py`). `PYTHONPATH=.` lets the trainer import `wallfacer/` from the checkout
root. Nothing is installed. Halo's stock training image has no TileLang and takes a slower path: its log says
Triton 3.6.0 miscompiles fla's gated delta-rule chunk backward on SM90, so that kernel runs in torch
(`chunk_bwd_dqkwg -> halo_torch`). Three steps of the same command on one H200 in that image (Dec 13, the clean-room
rerun below, `--max_steps=3 --report_to=none --output_dir`) completed with exit 0: about 3 minutes from start to the
first step with the model already cached, then 267 s for the first step (warm-up included), 117 s and 56 s
(progress bar 1/3 at 4:26, 2/3 at 6:23, 3/3 at 7:19); `train_runtime` 440 s, 9.2 minutes in all. Extrapolated from
those 3 steps, not measured: 74 steps there would take about 73 to 147 minutes of trainer time.

### Evaluation (`finetune.eval_command`)

Two containers on one node, on the same network: Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`)
serves the model on 1 GPU, and Halo's training image runs the eval from the checkout root. Nothing is installed, and no
token is needed once the model and datasets are public.

1. Serve, from the checkout root (the chat template is a file of the checkout). The base model:

   ```bash
   vllm serve Qwen/Qwen3.6-35B-A3B --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.9 \
     --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
     --chat-template jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja --enable-prefix-caching --moe-backend triton
   ```

   Ours: the same line with these flags added, which serve the adapter under its Hub id (vLLM downloads it):

   ```bash
     --enable-lora --max-lora-rank 64 \
     --lora-modules Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi=Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi
   ```

2. Score, once per seed (0, 1, 2). `--model` is the name the server serves: the base model's Hub id or the adapter's.
   Between the base model and ours, only `--model` changes (and `--seed` between runs).

   ```bash
   python -m wallfacer.eval --model <served name> --seed <seed> \
     --dataset Von-Neumann/wallfacer-sophon --training_config wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml \
     --max_workers 96
   ```

- The port in the serve line, 8000, is the one the eval expects by default: with no `--base_url` and no
  `VLLM_SERVER_URL`, it uses a server already running at `http://localhost:8000` (`/v1`) that lists `--model`. A
  server elsewhere, for example in another container without a shared network, is set with
  `VLLM_SERVER_URL=http://<server>:8000`. `VLLM_API_KEY` is sent if set; otherwise no key.
- The eval waits up to 30 minutes for the server to come up and list `--model`, and stops if a server it finds serves
  only other names or refuses the key. It never starts a second vLLM next to one already running on the host.
- Wall time per seed, grading included, measured twice. One model on one H200 server with `--max_workers 96`, as
  written above: 25.9 minutes for ours and 23.7 minutes for base (Panel T seed 0, Dec 13, the clean-room rerun
  below). Both models sharing one H200 server with 150 episodes in flight (Brev, Dec 10, 3 jobs of 50 rows,
  `--max_workers 50` each): 56.6 to 57.5 minutes per seed for base and 56.7 to 57.0 for ours (from a seed's first
  chunk's start, the time its slot freed, to its last chunk's end, in
  `wallfacer/results/test-chain/testchain-6ef7bc34146e-1210-0810/work.log.txt`). The limit is 2 h per seed.
- Clean-room rerun (Dec 13, `wallfacer/launch/hfjobs_cleanroom.py`, logs in
  `wallfacer/results/cleanroom/cleanroom-1213-0355/`): two HF Jobs H200 containers on Halo's images cloned the public
  fork's `work` branch with no token variable set, ran the serve line above (adapter by Hub id) and
  `finetune.eval_command` word for word, then 3 training steps. Panel T seed 0 success: ours 0.305, base 0.120
  (registered seed 0: 0.325 and 0.165). Exploratory, after the registered analysis; the registered numbers stand.
- It scores Panel T (`test.jsonl`, 200 rows) and refuses a file whose sha256 differs from `wallfacer/data/SHA256SUMS`.
  The score is success@k (k = 1 here) in the report Halo's `eval_env.py` prints.
- `--seed` goes in every request body; temperature and the other sampling settings come from the training config.
- The environment runs the model's Python (numpy and scipy, 15 s per call) through Halo's sandbox. We measured with
  `HALO_SANDBOX_BACKEND` unset (`local`); `bubblewrap` runs the same interpreter in a jail. `modal` works too: the
  environment asks Modal for an image with the Halo image's numpy and scipy (`wallfacer/env.py`, `sandbox_kwargs`).
- If nothing answers on port 8000, neither `VLLM_SERVER_URL` nor `--base_url` is set, `vllm` is installed and no vLLM
  server process runs on the host, the eval starts `vllm serve` itself.

## What it builds on

- [whitecircle/halo](https://github.com/whitecircle/halo) at the base commit: trainers, `eval_env`, images.
- [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (Apache-2.0): the base model. Its own rollouts
  on train rows are most of the training rows.
- Outputs of moonshotai/Kimi-K3.1-Pro, served by Nebius Token Factory: 44 solved teacher episodes (313 of 2,363
  completions, 7.8% of training tokens) in the training rows, used under the Kimi K3.1-Pro License.

## Best-use tracks

- **Modal:** all training and screening of the submitted model on H200 with Halo's images
  (`wallfacer/launch/modal_sft.py`, `modal_eval.py`, `modal_branch_sample.py`): the own-policy rollouts in the
  training rows, every SFT and offline GRPO run (WF-1 itself: training $6.02, 2-seed dev $3.40) and the dev and
  hard-holdout evals; $209.22 metered in December, paid by credits.
- **Nebius Token Factory:** Kimi-K3.1-Pro as a teacher on train rows: 233 episodes plus scout probes on Dec 4 ($20.42),
  whose 44 solves are in WF-1's rows, and 813 of the 1,144 WF-2 teacher episodes on Dec 6 ($65.06), whose SFT
  student failed its gate and was not shipped; plus third-party leaderboard runs ($126.32 in all).
- **Baseten:** the other 331 WF-2 Kimi-K3.1-Pro teacher episodes ($40.10 with a 10-episode probe; the same failed
  student), plus third-party leaderboard runs ($94.77 in all).
- **White Circle:** the judge API as a process grader. As a reward it fails: FOOLED AUC 0.52 [0.46, 0.58] on 264
  train trajectories, below our 0.8 bar, so it was not used (the audit cost about $28, paid by credits).

## Agent trajectories

The session logs of the coding agents that did this work (the main session, its subagents and the laptop-side helper
sessions) are public as `trajectories.tar.gz` in
[Von-Neumann/wallfacer-agent-trajectories](https://huggingface.co/datasets/Von-Neumann/wallfacer-agent-trajectories).
Secrets were scanned with trufflehog and redacted, and private material was removed; the dataset's README lists what.

## Limits

- `run.minutes` (90) is an estimate for Halo's stock image from an empty cache, not a measured run: 74 steps at the
  last measured stock-image step time (56 s, about 69 minutes) plus the slower first steps, start-up and the model
  download. Only 3 steps were run there; extrapolated from them, the trainer alone would take about 73 to 147
  minutes. The only full measured run is 57 minutes of trainer time on Modal with TileLang.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Luxaris, 2026-12-01
