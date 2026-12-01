# Wallfacer

Halo Competition project. The model is chosen by Gate 0 below. The track follows from it: `ft-hf` for a Qwen,
`ft-gpt-oss`, `ft-gemma` or `ft-nemotron` for a partner model.

**Question:** can RL post-training teach a small LLM to tell a false theory from falsified evidence?

The idea comes from the Sophons in *The Three-Body Problem*. A scientist agent runs experiments to recover a hidden
physical law. An adversary, **Sophon**, corrupts some of the measurements under a fixed interference budget. The
physics is consistent and the evidence is not. The agent has to repeat, cross-check and design counter-experiments
until it can state the true law and which observations were tampered with.

## Environment (Sophon)

- **World: real experimental settings, not bare formulas.** Each episode is a lab with instruments, a hidden law
  and a run log. The law draws a family and its parameters, as counterfactual variants of textbook laws (as
  NewtonBench does), so memorized physics misleads. Ground truth comes from the generator, so no labels are
  needed. Domains, first two first:
  1. **Collider:** a resonance search with two independent detectors (as ATLAS and CMS cross-check each other).
     Hidden: mass, width, cross-section scaling with beam energy. Tools: set beam energy, luminosity and
     trigger; read invariant-mass histograms per detector and the shift log.
  2. **Chemistry:** reaction kinetics and calorimetry in a reactor. Hidden: rate law, activation energy,
     reaction enthalpy. Tools: set temperature, concentrations and cooling; read thermocouples, a
     spectrometer and the lab notebook. Runaway exotherms can occur.
  3. **Nuclear decay** (cheap third domain): half-lives and branching ratios, read through counters with dead
     time.
- **Honest faults as well as sabotage.** Experiments also go wrong on their own: a miscalibrated calorimeter,
  dead channels, pileup, beam-energy drift, thermocouple drift, a contaminated reagent, a loose timing cable.
  The templates come from real cases: the OPERA "faster than light" neutrinos (a loose fibre cable), the
  750 GeV diphoton excess that went away, the 2008 LHC magnet-splice incident, BICEP2's dust, cold fusion's
  calorimetry, polywater's contamination and the Schön fabrications. The agent must flag every bad
  observation, whatever its cause.
- **Tools:** `run_experiment(inputs, instrument)`, a Python calculator/fitting sandbox, and
  `submit(law, flagged_observations, confidence)`. Each experiment costs budget. NewtonBench found that a code
  interpreter can make strong models stop exploring too early, so the sandbox gets an on/off ablation.
- **Evidence is not only numbers.** Part of it comes as text: instrument logs, calibration notes, a lab
  notebook with planted entries. Otherwise "repeat, take the median, RANSAC, then PySR" probably beats the LLM.
  Corrupted outputs must look exactly like honest ones: a format-only classifier must stay at chance.
- **Sophon (rule-based first), with elements from *The Three-Body Problem*:**
  - **The sophon blockade:** colliders give random, inconsistent results above an energy threshold while
    low-energy work stays honest. The agent must find the threshold and recover the law from the honest region,
    not conclude that "physics does not exist".
  - **The countdown:** an anomaly that shows up in only one instrument (the camera in the book). Cross-checking
    another instrument exposes it.
  - **The ETO mole:** a person in the lab plants false lab-notebook and shift-log entries. This is the text part
    of the evidence.
  - **Decoy physics:** fabricated points or a fake bump that supports a decoy law or particle, in one detector
    only.
  - **The Wallfacer rule:** sophons see every action but cannot read minds. The adaptive Sophon reacts to what
    the agent has queried (energy ranges, instruments, repeats), never to its hidden reasoning. So the trained
    skill is counter-experiment design, the way a Wallfacer hides the plan.
  - Plus i.i.d. noise and a consistent bias on one instrument that looks like a different exponent or constant.
- **The flickering universe (eval only):** a few episodes where every instrument is corrupted the same way, so the
  truth is not identifiable. The right answer there is low confidence. This tests calibration, not recovery.
- **Identifiability:** outside the flickering-universe eval episodes, some honest path always exists. Sophon
  corrupts at most one of at least three instruments, or one input regime (the blockade), and less than half of
  the repeats of any query. Every generated episode must pass an oracle check, or it is dropped: a robust
  estimator with full query access must recover the true law.
- **Clean episodes:** about 25% of training has `B = 0`, so "flag everything" does not pay.
- **Reward (rule-based, no LLM judge):** clipped log-error of the submitted law on extrapolation points,
  F1 of the flagged observations, a Brier score on `confidence`, and a small experiment-cost penalty applied
  only on successful episodes, so "submit at once" is not a local optimum. Symbolic match is checked with sympy.
  The White Circle judge is used for evaluation only.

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
| Non-LLM | repeat + median + RANSAC + PySR | is the LLM needed at all |
| Base | none | baseline |
| Base, warned | none; the prompt warns about corrupted data | is prompting enough |
| Base, best-of-n | none; majority vote at the same inference compute as the trained model | is sampling enough |
| RFT warm start (only if base success is under about 15%) | fine-tune on the base model's own successful episodes | gets RL off the floor without a teacher |
| Random reward | env-GRPO, shuffled reward | rules out gains from training alone |
| RL-acc | env-GRPO, law accuracy only | the naive reward |
| Wallfacer | env-GRPO, full reward, online difficulty filtering | the method |
| Wallfacer, no sandbox | env-GRPO, full reward, no Python tool | does the code tool help or hurt |

**Training data rules** (details in [TRAINING-OPTIONS.md](TRAINING-OPTIONS.md)): no GPT or Claude outputs in
any training data, because OpenAI's and Anthropic's terms forbid training competing models on them. Frontier APIs
are for evaluation only. Any teacher must be an open-weight model with a license that allows it. Every
decision uses a frozen dev split; the test split is touched once, with pre-registered metrics, 3 eval seeds and
bootstrap confidence intervals. Every run is reported, failures included.

The main eval holds out four axes: **law family** (not just parameters), **Sophon strategy** (the adaptive
adversary and one more are never seen in training), **honest-fault cases**, and **text-evidence templates**. It
also reports clean-data accuracy and the false-flag rate with no adversary, to show that the agent did not just
learn to distrust everything. Training and eval laws come from disjoint seeds and families, as the rules require
(no overlap).

**External transfer eval:** NewtonBench in its noisy setting
([code](https://github.com/HKUST-KnowComp/NewtonBench)), which the trained model never sees.

**Training watch-list:** RAGEN's "Echo Trap" collapse in multi-turn RL. Filter zero-variance groups and log the
reward std per group and the turns per episode.

Related work and the reasons for each decision: [RESEARCH.md](RESEARCH.md). The closest work is NewtonBench
(interactive law discovery, evaluation only). What is new here is the bounded adversary, scored flagging and RL
training.

## Compute

| Source | Credit | Use |
|---|---|---|
| Modal | ~$200 | evals, serving checkpoints, the Python sandbox (Modal Sandboxes), an RFT warm start |
| HuggingFace | 150 credits | env-GRPO runs (Jobs network group: vLLM server job + trainer job), datasets, writeup Space |
| NVIDIA Brev | $100 | env-GRPO runs (one VM with Docker compose) |
| OpenRouter / Nebius | API credits | Gate 0 and base-model evals; open-weight teacher traces only |
| White Circle | API credits | evaluation only (overconfident claims without evidence) |

**Env-GRPO does not run on Modal as documented.** Halo's vLLM server and trainer are two separate images linked over
IPv4-only NCCL, and Modal containers reach each other only over IPv6. So the RL budget is HF plus Brev (about
$250), unless a time-boxed (3 h) merged image makes Modal work. Cost guards, layouts and the run table are in
[TRAINING-PLAN.md](TRAINING-PLAN.md).

The local RTX 5080 (SM120, 16 GB) is not a supported Halo target. Use it for environment code and CPU tests only.

## Next steps

1. Environment and generator in `wallfacer/`, with CPU tests. Check that Sophon keeps the truth recoverable,
   and run the non-LLM baseline.
2. **Gate 0, model selection (API only, no GPU):** score candidates through OpenRouter, starting with
   gpt-oss-20b (it has a published agentic equation-discovery result and is Halo's default env-GRPO test model),
   then Qwen3.5-9B, Gemma 4 26B-A4B, Qwen3.6-35B-A3B, plus Qwen3-4B locally (Nemotron is out: neither rollout
   engine serves Nemotron-H for RL). GRPO
   learns only from groups with both a success and a failure, so a model passes if (a) at least 40% of train
   episodes get 1 to 7 successes out of 8 samples, and (b) pass@16 on the held-out split is above 0. Pick the
   smallest model that passes and beats the non-LLM baseline somewhere. Tune difficulty (`B`, family complexity)
   toward a mean success near 0.5. Pre-register this rule before looking.
3. Score the chosen base model on the eval split (one command, `finetune.eval_command`).
4. Smoke-test env-GRPO on Modal, then the full runs from the table.
5. Publish the datasets and adapter on HF, the writeup on an HF Space, then the X post.
