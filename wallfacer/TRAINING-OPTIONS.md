# Wallfacer training options: what is allowed, what is fair, what to run

## Summary

1. **Allowed:** synthetic and self-generated data are allowed (the manifest has a `generated_with` field). Distilling from open-weight models (gpt-oss, Qwen, Gemma, Nemotron, Mistral open weights) is safe. Distilling from OpenAI or Anthropic outputs breaks their terms ("develop models that compete"), so do not use GPT or Claude traces for training. Mistral's commercial terms only restrict image outputs.
2. **Eval:** one `eval_command` that the judges run "on the base model and on yours, 3 seeds". The judges also check for near duplicates and test on fresh items, so train and eval must come from disjoint generator seeds *and* disjoint law families and templates.
3. **License:** "trained models are subject to the license of their base model". gpt-oss-20b (Apache 2.0) and Qwen (Apache 2.0) are clean. Check the Gemma and Nemotron licenses before choosing either.
4. **Fair science:** freeze a dev split for every decision and a test split touched once. Pre-register the Gate 0 rule and the metrics. Use 3 training seeds where affordable and 3 eval seeds always, with bootstrap CIs. Add a random-reward control and the non-LLM baseline, and report every run.
5. **Recommendation 1 (main):** env-GRPO from the base model, with online difficulty filtering and an outcome reward plus rule-based flag/calibration terms. Sophon stays fixed and rule-based. This is the cheapest path to a real result.
6. **Recommendation 2 (if base success is low, under about 15%):** rejection-sampling fine-tuning (RFT/STaR) on the base model's *own* filtered successful episodes, then the same env-GRPO. No teacher, no license or overlap risk.
7. **Recommendation 3 (cheap ablations, not new pipelines):** best-of-n and self-consistency at matched inference compute, prompting-only baselines, a random-reward GRPO run and an accuracy-only reward run.
8. **Skip in 9 days:** a learned Sophon (self-play), process reward models, offline RL, and DPO/KTO as the main method. Each one is either a research project in itself or weaker evidence than online RL here.
9. **Convincing result:** the trained model beats the base, best-of-n at matched compute, and the non-LLM baseline on the held-out law families *and* held-out Sophon strategies (3 eval seeds, non-overlapping 95% CIs). Clean-data false-flag rate does not rise, and the random-reward control does not explain the gain.
10. Budget: about 50 H100-hours on Modal. That covers about two full GRPO runs plus one or two short controls ([INFERENCE] from Halo's sizing, see section 3.1).

---

## 1. Fair under the competition rules

Sources: [Terms](https://whitecircle.com/halo/competition/terms.md), `AGENTS.md` in the repo, `competition/submission.yaml` (the template), the guide's [How to submit](https://whitecircle.notion.site/p/How-to-submit-426c3dbe979081f7af37c3387c946dd8) page and the [FAQ](https://whitecircle.notion.site/p/FAQ-426c3dbe979081c080b1e974e1f9f6d2). The FAQ was read in a browser on 2026-12-01. It has no rule on distillation or API-generated training data; it says AI coding agents are allowed and prior work may be reused, provided the submission uses Halo.

### 1.1 May we distill from closed API models?

**Competition rules:** they do not forbid it, but they defer to licenses and to third-party terms.
- Terms 4.2: "You may build on existing open-source code, models and datasets and on your own prior work, provided that their licenses permit such use. You must attribute all third-party materials and list the models and datasets used, including their versions."
- Terms 3.1: "Credits provided by a Partner are subject to that Partner's terms, which you must accept and comply with."
- Terms 6.1: you warrant that "your Submissions do not infringe the rights of any third party."
- Manifest: `generated_with: []  # models that generated the data, each as "<service>: <model>"`.

**Provider terms (checked 2026-12-01):**

| Provider | Clause | Verdict |
|---|---|---|
| OpenAI ([terms](https://openai.com/policies/row-terms-of-use/)) | You may not "Use Output to develop models that compete with OpenAI." | Do not train on GPT outputs. Using them as an eval baseline or for judging is fine. |
| Anthropic ([commercial terms](https://www.anthropic.com/legal/commercial-terms) D.4) | May not "access the Services to build a competing product or service, including to train competing AI models". | Do not train on Claude outputs. |
| Mistral ([commercial terms](https://legal.mistral.ai/terms/commercial-terms-of-service) 3.3) | Only: "may not use image Outputs to develop or train any image generation product that competes". | Text outputs are allowed under the current terms. Open-weight Mistral models are cleaner still. |
| OpenRouter ([terms](https://openrouter.ai/terms)) | Forbids "reselling API access to Models or otherwise developing a competing service". | Training a small scientist model is not a competing routing service [INFERENCE]. The *served model's* own license still applies, so use open-weight models (gpt-oss Apache 2.0, Qwen Apache 2.0). |
| Nebius | Not checked. | Use it only to serve open-weight models, and the model license governs [INFERENCE]. |

**Bottom line:** teacher traces, if used at all, come only from open-weight models (for example gpt-oss-120b or Qwen3.6-35B-A3B via OpenRouter or Nebius), with each one listed in `generated_with` and in `builds_on`/attribution. Better still, use the base model's own samples (section 3.2), which removes the question entirely.

### 1.2 Synthetic and self-generated data

Allowed. The manifest asks for `dataset` ("where your FULL training dataset is, on HuggingFace"), `dataset_code` ("path of the code that generated it") and `generated_with`. A procedural generator is exactly what those fields describe. Obligations: the full dataset is public on HF ("a private model or dataset is judged as missing"), the cards say it is for the White Circle Halo Competition, and the generator code is in the public fork. For online RL the "dataset" is the set of episode seeds and configs plus logged rollouts. Publish the seed list and generator so a judge can regenerate them [INFERENCE: the rules do not say how env-RL datasets are judged; publishing both is the safe reading].

### 1.3 Train/eval overlap for a procedural environment

AGENTS.md: "Training data must not overlap the eval: the judges check for exact and near duplicates, test on fresh items and run a general check for regressions." Terms 5.1(b) forbid using "hidden evaluation data", and 5.1(a) forbid tailoring "a Submission to the benchmark rather than to the workload".

For a generator, "near duplicate" plausibly includes the same law form with different constants. So:
- Split by **law family**, **Sophon strategy**, **text-evidence template** and **generator seed range**, not by seed alone. Write the split as code (hash of family name, for example), freeze it, and log its hash.
- Run a dedupe script over the published train rollouts against the eval prompts (exact plus n-gram or MinHash), and publish its output.
- "Test on fresh items": the judges may draw new seeds. So the eval must hold up on fresh draws, which is another reason never to tune on test.
- "General check for regressions": run a small general benchmark (for example a math or instruction-following subset) on base and trained, so a regression is known before the judges find it [INFERENCE about what they run].

### 1.4 Reproducible on 3 seeds?

Yes. Manifest: `eval_command: ""  # ONE command that scores a model. We run it on the base model and on yours, 3 seeds.` Terms 7.1: "White Circle reruns leading recipes to verify that they are reproducible." AGENTS.md: "Every number in `result` comes from a run you can point to... at least three times each... Never write a number you did not measure." The eval must take a seed, fix the sampling seed and the episode set, and run in reasonable time. The rerun rules about "a few minutes" and the 30-minute budget are written for optimization tracks, but a short eval is still wise.

### 1.5 Base model license

Yes, it matters. Terms 6.2(c): "trained models are subject to the license of their base model". Terms 4.2 requires that licenses "permit such use". gpt-oss-20b and Qwen3.x are Apache 2.0 [INFERENCE: verify on each HF model card]. Gemma uses the Gemma Terms of Use, and Nemotron uses an NVIDIA open model license. Both likely allow fine-tuning and redistribution with conditions, but read them before Gate 0 picks either one [INFERENCE].

---

## 2. Fair as science

| Requirement | Concretely for Wallfacer |
|---|---|
| **Splits** | Three frozen splits: `train` (generator families A), `dev` (held-out seeds of A plus one dev-only family, used for every decision: Gate 0, hyperparameters, checkpoint choice, reward weights) and `test` (held-out families, the adaptive Sophon and one more strategy, held-out fault and text templates, flickering-universe episodes). Test is run **once per final model**. Thoth used test as dev, so this time the split is enforced in code: the test generator lives behind a flag that only `eval_command --split test` sets, and every test run is logged. |
| **Pre-registration** | Before Gate 0, commit a `PREREG.md` (private repo, timestamped by git) with the Gate 0 rule, the primary metric (for example law log-error on held-out families under Sophon), secondary metrics (flag F1, Brier, clean false-flag rate), the comparisons, the stopping rule and the test-once rule. Deviations get reported, not hidden. |
| **Matched compute and samples** | Compare at equal *environment episodes* and report GPU-hours. SFT+RL gets its SFT data-collection rollouts counted against its budget. Test-time baselines get matched *inference* compute: best-of-n with n chosen so total tokens are about equal to the trained model's single sample plus amortized training rollouts. At minimum, report a curve over n. |
| **Same tool access** | Every LLM arm (base, prompted, SFT, RL variants, frontier reference) gets the same Python sandbox, the same query budget, the same turn and token caps and the same system prompt. The non-LLM baseline gets the same query budget. "No sandbox" is an explicit ablation, not a silent difference. |
| **Seeds and CIs** | 3 eval seeds always (the rules require it). Bootstrap 95% CIs over episodes, and report per-seed numbers. Training seeds: 3 for the main run is ideal but likely unaffordable. If only 1, say so and treat the gain as one run's evidence. |
| **Random-reward control** | [Shao et al. 2025, "Spurious Rewards"](https://arxiv.org/abs/2506.10947) showed that random rewards alone raise Qwen2.5-Math MATH scores, by eliciting existing behavior such as code use. A short GRPO run with a shuffled or random reward at the same steps separates "RL on our reward" from "any RL perturbation or format fixing". |
| **Non-LLM baseline** | Robust regression (repeat plus median, RANSAC) plus symbolic search (PySR) with the same query budget, reported next to every model, per Thoth lesson 4. |
| **pass@k check** | [Yue et al. 2025](https://arxiv.org/abs/2504.13837) found RLVR raises pass@1 but often not pass@k at large k. Report pass@1 and pass@k for base and trained, so the claim stays honest ("sharpens" versus "new capability"). |
| **Report failures** | Every run in the manifest and writeup, including collapsed runs (RAGEN's ["Echo Trap"](https://arxiv.org/abs/2504.20073)), the null random-reward result, regressions on clean data and the general check. AGENTS.md demands "every point you measured". |
| **Hacking audit** | Read 20 random successful test trajectories by hand. Check flag-everything and submit-at-once rates, and confidence distributions. |

---

## 3. The options

Cost assumptions [INFERENCE]: Modal H100 at about $3.95/h with about $200 gives about 50 H100-hours. A 20B MoE (gpt-oss-20b, 3.6B active) with LoRA, 1 vLLM GPU plus 1 to 2 trainer GPUs, 8 rollouts per prompt, multi-turn episodes of about 4 to 8k tokens: roughly 150 to 300 GRPO steps in 8 to 12 hours on 2 to 3 GPUs, so **about 20 to 35 H100-h per full run**. A 4B to 9B dense model costs about half. Smoke-test first and measure.

### 3.1 env-GRPO from the base model
- **How:** sample G=8 multi-turn episodes per environment seed, compute the rule-based reward, use group-normalized advantages, apply the policy-gradient update. Halo supports it natively (`agent-docs/training-methods/async-grpo/environments/custom.md`).
- **Evidence:** [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (RL from a base model with verifiable rewards). Multi-turn agentic: [RAGEN/StarPO](https://arxiv.org/abs/2504.20073) (also documents collapse), [ReTool](https://arxiv.org/abs/2504.11536) (RL with a code interpreter), [Search-R1](https://arxiv.org/abs/2503.09516) (multi-turn tool RL), [DeepSWE / rLLM](https://github.com/agentica-project/rllm) [INFERENCE: check citation]. No RL-trained adversarial law-discovery agent found; NewtonBench is eval only ([code](https://github.com/HKUST-KnowComp/NewtonBench)).
- **Cost:** about 20 to 35 H100-h per run.
- **Risks:** zero gradient if base success is near 0 or 1 (hence Gate 0), Echo-Trap collapse, reward hacking of flags and confidence, long episodes hitting token caps.
- **9-day fit:** best. It is the native Halo path and needs no data collection.

### 3.2 RFT / STaR / expert iteration, then RL
- **How:** sample K episodes per train seed from the base (or an open-weight teacher), keep the ones above a reward threshold, SFT on them (one round = RFT; repeated = expert iteration or ReST-EM), then optionally run GRPO.
- **Evidence:** [STaR](https://arxiv.org/abs/2203.14465), [RFT (Yuan et al.)](https://arxiv.org/abs/2308.01825), [ReST-EM](https://arxiv.org/abs/2312.06585) (self-generated beats human data on MATH and APPS), [Expert iteration vs RL (Havrilla et al.)](https://arxiv.org/abs/2403.04642) (EI is competitive with PPO for reasoning), agentic: [FireAct](https://arxiv.org/abs/2310.05915), [AgentTuning](https://arxiv.org/abs/2310.12823). Teacher-trace SFT then RL is the DeepSeek-R1 "cold start" recipe.
- **Cost:** sampling on the vLLM GPU is cheap (about 2 to 4 H100-h for a few thousand episodes), plus a LoRA SFT of about 1 to 2 H100-h. Teacher traces via an open-weight API cost API credits only.
- **Risks:** Thoth lesson 3, memorization of templates. That is mitigated here because traces come from the model's own varied reasoning, not code templates, but still check held-out families. Filtering on outcome keeps lucky-guess trajectories (filter with a strict threshold *and* a flag-F1 floor). It narrows diversity, which can hurt later RL exploration.
- **9-day fit:** good as a warm start *only if* Gate 0 shows low success. Self-generated data avoids the license question. Teacher data adds a confound (is the gain the teacher or the method?) and must be reported as such.

### 3.3 DPO or KTO on trajectory pairs
- **How:** pair high- and low-reward episodes from the same seed (DPO) or label single episodes good or bad (KTO), then do an offline preference update.
- **Evidence:** [DPO](https://arxiv.org/abs/2305.18290), [KTO](https://arxiv.org/abs/2402.01306), agentic trajectory DPO: [ETO](https://arxiv.org/abs/2403.02502), [Agent Q](https://arxiv.org/abs/2408.07199) (MCTS plus step DPO for web agents). Iterative or online DPO usually trails online RL on verifiable tasks ([Xu et al. 2024, "Is DPO superior to PPO"](https://arxiv.org/abs/2404.10719)).
- **Cost:** low (same sampling as RFT plus one cheap training pass).
- **Risks:** long multi-turn sequences make sequence-level DPO noisy, and verbosity drift. It is offline, so it does not adapt to the model's new errors.
- **9-day fit:** fine as a cheap comparison arm, weak as the headline. Skip unless GRPO is blocked.

### 3.4 Offline RL from logged trajectories
- **How:** learn a value or Q function from logged episodes (for example ILQL, or Digi-Q style), then extract a policy.
- **Evidence:** [ILQL](https://arxiv.org/abs/2206.11871), [ArCHer](https://arxiv.org/abs/2402.19446) (offline-to-online), [Digi-Q](https://arxiv.org/abs/2502.15760) (offline Q for device control).
- **Cost:** moderate, plus engineering of a value head that Halo likely lacks [INFERENCE].
- **Risks:** heavy implementation, distribution shift, little evidence for LLM scientific reasoning.
- **9-day fit:** poor. Skip.

### 3.5 Curriculum and online difficulty filtering
- **How:** drop groups whose rewards are all equal (zero variance), and sample environment difficulty (`B`, family complexity, number of instruments) to keep mean success near 0.5. Optionally use a staged curriculum: clean, then honest faults, then Sophon.
- **Evidence:** [DAPO dynamic sampling](https://arxiv.org/abs/2503.14476), RAGEN's variance filtering, [Kimi k1.5 curriculum](https://arxiv.org/abs/2501.12599), [AdaRFT](https://arxiv.org/abs/2504.05520) [INFERENCE: check citation]. For environments generally: [PLR, Prioritized Level Replay](https://arxiv.org/abs/2010.03934).
- **Cost:** about free (it saves compute).
- **Risks:** the curriculum leaks test difficulty if tuned on test (tune on dev only). Filtering hides how many seeds were unlearnable, so log it.
- **9-day fit:** essential. Add it to every RL arm.

### 3.6 Learned Sophon (self-play) versus fixed rule-based Sophon
- **How (learned):** a second policy picks corruptions to minimize the scientist's reward, constrained by the identifiability oracle. PAIRED uses regret against an antagonist to keep tasks solvable.
- **Evidence:** [PAIRED](https://arxiv.org/abs/2012.02096), [Asymmetric self-play (Sukhbaatar et al.)](https://arxiv.org/abs/1703.05407), LLM self-play: [SPIRAL](https://arxiv.org/abs/2506.24119), [Absolute Zero](https://arxiv.org/abs/2505.03335), [SPAG](https://arxiv.org/abs/2404.10642). "ARES" as named in the brief could not be pinned to one paper [INFERENCE: several unrelated works use the name], so it is not cited.
- **Cost:** two policies, about 2x rollout compute, plus stability tuning.
- **Risks:** non-stationary training, adversary collapse to trivial or unsolvable corruptions, and no time to debug.
- **9-day fit:** no. Keep Sophon **rule-based and parameterized** (strategy set plus a bounded adaptive rule that reacts to queried regions). That still tests generalization to unseen strategies at eval. Mention the learned Sophon as future work. A cheap middle ground: the "adaptive" rule-based Sophon picks the corruption that hurts the *current* checkpoint most on dev, refreshed once per day (PLR-like). Its strategies must not include the held-out test strategies.

### 3.7 Process rewards versus outcome rewards
- **Outcome:** law log-error, flag F1, Brier and a cost penalty. This is already planned, all rule-based, and hard to hack except via flags and confidence.
- **Process:** a learned PRM ([Lightman et al.](https://arxiv.org/abs/2305.20050)) needs labeled steps, which are unavailable. Implicit PRM ([PRIME](https://arxiv.org/abs/2502.01456)) adds a model. Rule-based shaping per turn (for example a bonus for repeating a query on a suspected instrument) is easy but invites hacking and encodes our strategy, so it is the Thoth templating risk again.
- **Verdict:** outcome reward plus the existing auxiliary terms. Report an accuracy-only ablation (already in the README table). No PRM.

### 3.8 Turn-level credit assignment
- **How:** assign advantages per turn rather than per episode. Options: hierarchical critic ([ArCHer](https://arxiv.org/abs/2402.19446)), turn-level step-group advantages ([GiGPO](https://arxiv.org/abs/2505.10978)), a turn-level critic with privileged info ([SWEET-RL](https://arxiv.org/abs/2503.15478)), multi-turn PPO with a value head.
- **Evidence:** GiGPO reports gains over GRPO on ALFWorld and WebShop with no extra critic. ArCHer and SWEET-RL gain on multi-turn tasks.
- **Cost:** GiGPO-style needs only grouping of identical states, which is rare with free-text tool calls. A critic needs a value model.
- **9-day fit:** episodes are short (about 5 to 15 turns), so episode-level GRPO is probably adequate. Do not build it. Mention it as the next step if long episodes stall.

### 3.9 Test-time methods (no training)
- **How:** best-of-n with an oracle-free selector (self-reported confidence, or agreement of the law across samples), self-consistency (majority over the submitted law's sympy-canonical form, union or majority vote of flags).
- **Evidence:** [Self-consistency](https://arxiv.org/abs/2203.11171), [Large Language Monkeys](https://arxiv.org/abs/2407.21787) (coverage scales with samples), [Snell et al.](https://arxiv.org/abs/2408.03314) (test-time compute versus parameters).
- **Cost:** API or vLLM inference only.
- **Role:** a **required baseline**. If RL does not beat self-consistency at matched compute, the training adds little. Note: best-of-n *with the true reward* is an oracle and is reported only as an upper bound (pass@n).

### 3.10 Prompting-only baselines
- Zero-shot with the tool. A prompt that explicitly warns about adversarial corruption and suggests repeats and cross-instrument checks ("skeptic prompt"). A few-shot prompt with dev-family examples. Reflexion-style retry ([Reflexion](https://arxiv.org/abs/2303.11366)). A frontier prompted model (GPT or Claude via API, **eval only**, which is allowed) as a reference ceiling.
- Costs only API credits. The skeptic prompt is the important one: it shows whether RL taught anything that a sentence of instructions does not.

---

## 4. Recommendation

### Pipeline A (main): base, then env-GRPO with difficulty filtering, fixed Sophon
Arms: Base, Base+skeptic prompt, self-consistency@n, non-LLM baseline, **GRPO full reward**, GRPO accuracy-only, GRPO random-reward (short), and the frontier prompted reference.

### Pipeline B (fallback or second arm): base, then RFT on own successes, then env-GRPO
Use it if Gate 0 gives fewer than 40% learnable seeds, or mean success under about 15%. Also report RFT alone, since it is a cheap and informative arm. Count its sampling compute in the budget.

### Pipeline C (only if ahead of schedule): Pipeline A plus the daily-refreshed adaptive rule-based Sophon
Same as A, but the training Sophon strategy mix is reweighted toward what currently hurts the checkpoint on dev. Compare with A on the held-out test strategies.

### Day-by-day (Dec 1 to Dec 10)

| Day | Work | GPU-h |
|---|---|---|
| Dec 1-2 | Environment, generator, oracle check, frozen splits plus hashes, PREREG.md, non-LLM baseline, dedupe script, `eval_command` with seed | 0 |
| Dec 3 | Gate 0 via API on dev only. Pick the model, tune difficulty on dev. Prompting and self-consistency baselines on dev | 0 |
| Dec 4 | Modal smoke test (20 steps). Measure step time, then fix the budget. If needed, collect Pipeline B self-samples | 3-6 |
| Dec 5-6 | Main GRPO run (full reward) | 20-30 |
| Dec 7 | Accuracy-only run (short or matched) and random-reward run (about 1/3 length). Or RFT if Pipeline B | 10-15 |
| Dec 8 | Choose the checkpoint on dev. Run test **once** per final model, 3 seeds, plus general-regression check and pass@k | 2-4 |
| Dec 9 | HF datasets and model public, cards, writeup Space, manifest, fresh-clone eval rerun | 1 |
| Dec 10 | Buffer, X post, final review. Push nothing after the cutoff | 0 |

The budget is tight: about 40 to 55 H100-h against about 50 on Modal. Brev's $100 is the overflow. If a smaller model passes Gate 0, use it.

### Controls each pipeline needs
- All: frozen dev/test, pre-registration, same tools and caps, 3 eval seeds with bootstrap CIs, non-LLM baseline, skeptic-prompt baseline, self-consistency at matched compute, clean-data false-flag rate, a general regression check, a dedupe report and every run reported.
- A: random-reward control and accuracy-only ablation.
- B: RFT-only arm, and the sampling compute counted. If an open-weight teacher is used, a teacher-only prompted score, and `generated_with` filled.
- C: A as its direct control, evaluated on the held-out Sophon strategies only.

### What counts as convincing
- The trained model beats Base, the skeptic prompt and self-consistency@n (matched tokens) on **test** law accuracy under Sophon, with 95% CIs that do not overlap across 3 eval seeds.
- It beats the non-LLM baseline on at least the text-evidence and adaptive-Sophon slices (Thoth lesson 4).
- Gains hold on **held-out families and held-out Sophon strategies**, not just held-out seeds.
- Flag F1 rises *without* a higher clean-data false-flag rate, and the Brier score improves (calibration, including flickering-universe episodes).
- The random-reward control is clearly below the full-reward run, and the full reward beats accuracy-only on flag F1 and Brier.
- No regression on the general check, and any NewtonBench-noisy transfer reported whatever its sign.
