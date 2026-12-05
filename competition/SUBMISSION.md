# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.6-35B-A3B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, modal, openrouter, nebius, baseten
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

## How to reproduce

```bash
PYTHONPATH=. torchrun --nproc_per_node=1 wallfacer/rft/offline_grpo_adv.py wallfacer/configs/wallfacer-qwen36-w3-grpo.yaml
```

One H200; 57 minutes as measured on Modal. The config reads the training rows from
[Von-Neumann/wallfacer-qwen36-w3-grpo-rows](https://huggingface.co/datasets/Von-Neumann/wallfacer-qwen36-w3-grpo-rows)
(built by `wallfacer/rft/episode_rows.py`). `PYTHONPATH=.` lets the trainer import `wallfacer/` from the checkout
root. Nothing is installed: our measured run had TileLang in the image, and without it the checkout's Halo uses its
own fallback kernel (`halo/kernels/gated_delta_backward.py`), whose run time we have not measured.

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

   ```bash
   VLLM_SERVER_URL=http://<server>:8000 python -m wallfacer.eval --model <served name> --seed <seed> \
     --dataset Von-Neumann/wallfacer-sophon --training_config wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml \
     --max_workers 96
   ```

- The eval waits for the server to list `--model` and stops if it serves only other names.
- It scores Panel T (`test.jsonl`, 200 rows) and refuses a file whose sha256 differs from `wallfacer/data/SHA256SUMS`.
  The score is success@k (k = 1 here) in the report Halo's `eval_env.py` prints.
- `--seed` goes in every request body; temperature and the other sampling settings come from the training config.
- The environment runs the model's Python (numpy and scipy, 15 s per call) through Halo's sandbox. We measured with
  `HALO_SANDBOX_BACKEND` unset (`local`); `bubblewrap` runs the same interpreter in a jail. `modal` works too: the
  environment asks Modal for an image with the Halo image's numpy and scipy (`wallfacer/env.py`, `sandbox_kwargs`).
- Without `VLLM_SERVER_URL` (or `--base_url`), the eval starts `vllm serve` itself, which needs vLLM in the same image.

## What it builds on

- [whitecircle/halo](https://github.com/whitecircle/halo) at the base commit: trainers, `eval_env`, images.
- Outputs of moonshotai/Kimi-K3.1-Pro, served by Nebius Token Factory: 44 teacher episodes in the training rows, used
  under the Kimi K3.1-Pro License.

## Limits

- The run time above is from a run with TileLang installed. Without it, one training step of the same command
  completed in a smoke (`wallfacer/launch/judge_smoke_results.md`); the full run's time is not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Luxaris, 2026-12-01
