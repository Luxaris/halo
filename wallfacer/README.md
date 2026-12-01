# Wallfacer

Halo Competition project, track `ft-hf`, model `Qwen/Qwen3-4B-Instruct-2507`.

**Question:** can RL post-training teach a small LLM to tell a false theory from falsified evidence?

The idea comes from the Sophons in *The Three-Body Problem*. A scientist agent runs experiments to recover a hidden
physical law. An adversary, **Sophon**, corrupts some of the measurements under a fixed interference budget. The
physics is consistent and the evidence is not. The agent has to repeat, cross-check and design counter-experiments
until it can state the true law and which observations were tampered with.

## Environment (Sophon)

- **World:** a procedurally generated law per episode, such as `F = k·m^a·x^b`, a damped oscillator or a modified
  inverse-square force. Episodes draw both a functional family and its parameters. Ground truth comes from the
  generator, so no labels are needed.
- **Tools:** `run_experiment(inputs, instrument)`, `submit(law, flagged_observations, confidence)`. Each call costs
  budget.
- **Sophon (rule-based first):** a per-episode interference budget `B`. The strategies are i.i.d. noise, a
  systematic bias on one instrument, fabricated points that support a decoy law, and adaptive sabotage of the
  hypothesis the agent is currently testing. With `B` bounded, at least one instrument or repetition path stays
  honest, so the truth can always be recovered.
- **Reward:** held-out predictive accuracy of the submitted law, plus F1 of the flagged observations, a calibration
  term on `confidence`, and a penalty for experiments used.

The environment is a Halo `EnvironmentBase` subclass under `wallfacer/`, passed as `environment_cls`. See
[custom environments](../agent-docs/training-methods/async-grpo/environments/custom.md) and
[`halo/environments/environment_base.py`](../halo/environments/environment_base.py).

## Experiments

| Run | Training | Purpose |
|---|---|---|
| Base | none | baseline |
| SFT | teacher demonstrations (OpenRouter) | imitation ceiling |
| RL-acc | env-GRPO, law accuracy only | the naive reward |
| Wallfacer | env-GRPO, full reward | the method |

The main eval is held out by **law family**, not just by parameters, and **Sophon strategy**: the adaptive
adversary is never seen in training. It also reports clean-data accuracy, to show that the agent did not just learn
to distrust everything. Training and eval laws are generated from disjoint seeds and families, as the rules require
(no overlap).

## Compute

| Source | Credit | Use |
|---|---|---|
| Modal | ~$200 (~50 H100-h) | env-GRPO runs: 1 GPU for vLLM + 1–3 for the trainer |
| HuggingFace | 150 credits | evals, Jobs, writeup Space |
| NVIDIA Brev | $100 | overflow |
| OpenRouter / Nebius | API credits | SFT teacher traces |
| White Circle | API credits | policy reward term (overconfident claims without evidence) |

The local RTX 5080 (SM120, 16 GB) is not a supported Halo target. Use it for environment code and CPU tests only.

## Next steps

1. Environment and generator in `wallfacer/`, with CPU tests. Check that Sophon keeps the truth recoverable.
2. Score the base model on the eval split (one command, `finetune.eval_command`).
3. Smoke-test env-GRPO on Modal, then the full runs from the table.
4. Publish the datasets and adapter on HF, the writeup on an HF Space, then the X post.
