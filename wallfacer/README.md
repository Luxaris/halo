# Wallfacer

Halo Competition project. The model is chosen by Gate 0 below. The track follows from it: `ft-hf` for a Qwen,
`ft-gpt-oss`, `ft-gemma` or `ft-nemotron` for a partner model.

**Question:** can RL post-training teach a small LLM to tell a false theory from falsified evidence?

The idea comes from the Sophons in *The Three-Body Problem*. A scientist agent runs experiments to recover a hidden
physical law. An adversary, **Sophon**, corrupts some of the measurements under a fixed interference budget. The
physics is consistent and the evidence is not. The agent has to repeat, cross-check and design counter-experiments
until it can state the true law and which observations were tampered with.

## Environment (Sophon)

- **World:** a procedurally generated law per episode, such as `F = k·m^a·x^b`, a damped oscillator or a modified
  inverse-square force. Episodes draw both a functional family and its parameters. Ground truth comes from the
  generator, so no labels are needed.
- **Tools:** `run_experiment(inputs, instrument)`, a Python calculator/fitting sandbox, and
  `submit(law, flagged_observations, confidence)`. Each experiment costs budget.
- **Sophon (rule-based first):** a per-episode interference budget `B`. The strategies are i.i.d. noise, a
  systematic bias on one instrument, fabricated points that support a decoy law, and adaptive sabotage of the
  hypothesis the agent is currently testing. With `B` bounded, at least one instrument or repetition path stays
  honest, so the truth can always be recovered.
- **Reward:** held-out predictive accuracy of the submitted law, plus F1 of the flagged observations, a calibration
  term on `confidence`, and a penalty for experiments used.

The environment is a Halo `EnvironmentBase` subclass under `wallfacer/`, passed as `environment_cls`. See
[custom environments](../agent-docs/training-methods/async-grpo/environments/custom.md) and
[`halo/environments/environment_base.py`](../halo/environments/environment_base.py).

## Lessons from Thoth

These come from Thoth labs v43, v46, v48 and v49 and the 2026-11-09 critic review.

1. **Capability floor.** Bart (2.8B) was at the floor even on plugging numbers into a stated formula. Modern
   1.5B to 3B models passed only that rung and one-step problems. Setting up conservation without the
   formula scored 5% or less. The open request-experiments task scored about 0 for every model. GRPO has
   no gradient when every rollout fails, so the base model must already solve some episodes.
2. **Arithmetic and token caps, not just reasoning.** Many modern-model failures were lost factors of 10,
   or hitting the token cap mid-algebra. Hence the Python tool and a generous context budget.
3. **Templated SFT gives memorization, not transfer.** T48 learned its trained families (59/72) and scored
   0/48 on new ones. Do not SFT on code-templated traces. Use diverse teacher traces, or RL from the base.
4. **A closed answer grammar is solvable without intelligence.** A 30-line rule reader tied the "neutron"
   model on 500/500 episodes. Report a non-LLM baseline (robust regression plus symbolic search) next to
   every model. Design Sophon so that this baseline is beatable, for example with evidence that comes as
   text (instrument logs, lab notes), not just numbers.
5. **Leaks.** Keep held-out families out of every artifact from day one: traces, prompts, selection, and
   go/no-go decisions.

## Experiments

| Run | Training | Purpose |
|---|---|---|
| Non-LLM | robust fit + symbolic search | is the LLM needed at all |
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

1. Environment and generator in `wallfacer/`, with CPU tests. Check that Sophon keeps the truth recoverable,
   and run the non-LLM baseline.
2. **Gate 0, model selection (API only, no GPU):** score candidates on the train and held-out splits through
   OpenRouter: Qwen3.5-9B, gpt-oss-20b, Gemma 4 26B-A4B, Nemotron 3.5 Lightning, Qwen3.6-35B-A3B, plus
   Qwen3-4B locally. Pick the smallest model that solves 15–60% of train episodes (RL needs some successes and
   room to improve) and beats the non-LLM baseline somewhere. Pre-register this rule before looking.
3. Score the chosen base model on the eval split (one command, `finetune.eval_command`).
4. Smoke-test env-GRPO on Modal, then the full runs from the table.
5. Publish the datasets and adapter on HF, the writeup on an HF Space, then the X post.
