# Wallfacer: related work and design decisions

Research date: 2026-12-01. Every paper claim links to the paper. Claims I did not check in a primary source are
marked [INFERENCE].

## Decisions

Ranked by how much they change the outcome.

1. **Position Wallfacer as "NewtonBench plus an adversary plus RL training", and cite NewtonBench as the closest
   work.** NewtonBench already does interactive black-box law discovery with counterfactual law shifts, and it reports
   that frontier agents are "extremely fragile" to plain Gaussian noise. Nobody I found trains a model with RL to
   recover a law while an adversary tampers with the measurements. The new parts are the bounded adversary, the
   flagged-observation output, and the RL training. Interactive law discovery is not new.
   Cites: [NewtonBench](https://arxiv.org/abs/2510.07172), [SR-Scientist](https://arxiv.org/abs/2510.11661),
   [Agents' Overreliance on Unreliable Tools](https://arxiv.org/abs/2609.05587). Confidence: high.

2. **Start Gate 0 with gpt-oss-20b. Keep 4B only as a stretch goal.** gpt-oss-20b is the only candidate with a
   published agentic equation-discovery result: 42.6% Acc0.01 on LLM-SRBench with SR-Scientist, against 29.5% for
   PySR. The same paper RL-trained Qwen3-Coder-30B-A3B from 32.3% to 40.9%, so GRPO works on a 3B-active MoE in this
   kind of task. Halo's env-GRPO end-to-end tests also default to `unsloth/gpt-oss-20b-BF16`, which lowers the
   infrastructure risk. On the 4B end, the closest result (DAPO on Qwen3.5-4B for picking good evidence out of
   contaminated retrieval) gained only 22.5% to 26.5%, and the gain did not survive multiple-comparison correction.
   Cites: [SR-Scientist](https://arxiv.org/abs/2510.11661), [SelectBench](https://arxiv.org/abs/2607.20090),
   `agent-docs/contributing/README.md` (`HALO_TEST_ENV_GRPO_*_MODEL`). Confidence: medium. Gate 0 still decides.

3. **Make numbers alone not enough to win, or the non-LLM baseline wins.** If Sophon only perturbs numbers, the
   baseline "repeat every query, take the median, vote across instruments, RANSAC, then PySR on the inliers" should
   beat a small LLM, because PySR is already competitive on data fit in NewtonBench and LLM-SRBench. To keep the LLM
   needed: (a) give part of the evidence as text (instrument logs, calibration notes, a lab notebook with planted
   entries), (b) use counterfactual laws so that physics priors mislead, (c) use systematic per-instrument biases
   that look like a different exponent or constant unless the agent cross-checks. Run the baseline before you train.
   Cites: [NewtonBench, App. E.5](https://arxiv.org/abs/2510.07172), [PySR](https://arxiv.org/abs/2305.01582),
   [SR-Scientist Table 1](https://arxiv.org/abs/2510.11661). Confidence: high on the risk, [INFERENCE] on the size
   of the effect.

4. **Bound Sophon with a formal identifiability rule and test it in the generator.** If the corrupted points
   outnumber the honest ones on every path, the truth is only "list-decodable": no method can pick it out of a short
   list of candidates. Use these rules: corrupt at most one of at least three instruments; or keep the corrupted
   fraction of every repeatable query under 1/2; or set a total corruption budget `C` as in corruption-robust
   bandits. Then, for each episode, run an oracle robust estimator with full query access and reject episodes
   where it does not recover the true law. NewtonBench includes a solvability proof (its App. E.2), which is the
   template to copy. Cites: [List-decodable regression](https://arxiv.org/abs/1905.05679),
   [Corruption-robust bandits](https://arxiv.org/abs/1803.09353), [NewtonBench](https://arxiv.org/abs/2510.07172).
   Confidence: high.

5. **Use a proper scoring rule for confidence, an F1 that cannot be gamed, and continuous accuracy. Keep the reward
   rule-based.** Use a Brier term on `confidence` (RLCR proves that bounded proper scoring rules give accuracy and
   calibration together). Score law accuracy as a clipped log-error on extrapolation points, as in SR-Scientist,
   not as exact match: on a 0.8B search agent, the exact-match-only reward was the worst of three shapes. Check
   symbolic accuracy with sympy, not with an LLM judge. Use the White Circle judge for evaluation only, not as a
   reward term. Cites: [RLCR](https://arxiv.org/abs/2507.16806), [SR-Scientist](https://arxiv.org/abs/2510.11661),
   [RLVR for small search agents](https://arxiv.org/abs/2609.28765). Confidence: medium-high.

6. **Change the Gate 0 rule from "15-60% of episodes solved" to a rule about variance and coverage.** GRPO learns
   only from groups that contain both a success and a failure. Expected improvement is bounded below by the variance
   p(1-p) of success, which peaks at p = 0.5. RLVR rarely solves what the base model cannot solve at large k. Gate on
   both of these: (a) at least 40% of train episodes have 1 to G-1 successes out of G = 8 [INFERENCE threshold], and
   (b) base pass@16 on the held-out adaptive Sophon is above 0. Tune difficulty with `B` and family complexity so
   that mean p is near 0.5. Cites: [Online difficulty filtering](https://arxiv.org/abs/2504.03380),
   [DAPO](https://arxiv.org/abs/2503.14476), [Yue et al.](https://arxiv.org/abs/2504.13837). Confidence: high.

7. **Redefine "adaptive Sophon" so that it reacts to the agent's queries, not to its hidden hypothesis.** An
   adversary that sabotages "the hypothesis being tested" has to read the agent's mind, and the non-LLM baseline
   defeats it by querying at random. Make the adaptive adversary target the input regions and instruments the agent
   has queried so far, and the repeats it asked for. The skill being trained is then counter-experiment design
   (query where Sophon did not expect, switch instruments), which is the Three-Body framing. Cites:
   [Corruption-robust bandits](https://arxiv.org/abs/1803.09353) (adaptive adversary with a budget),
   [TRUST-Bench](https://arxiv.org/abs/2605.17453) (trust built up and then exploited). Confidence: medium
   [INFERENCE on the baseline argument].

8. **Hold out three axes and add one external transfer eval.** Hold out law families, Sophon strategies (adaptive
   plus one more) and the text-evidence templates. Report clean-data accuracy and a no-adversary false-flag rate.
   Then run the trained model on an external benchmark it never saw: NewtonBench with its noise setting (code is
   public), or the corrupted-tool setup of "Agents' Overreliance on Unreliable Tools". That paper found SFT and DPO
   gave limited gains, so any transfer from RL there is a strong result. Cites:
   [NewtonBench code](https://github.com/HKUST-KnowComp/NewtonBench),
   [Overreliance](https://arxiv.org/abs/2609.05587). Confidence: medium (whether the Overreliance code is released
   is [INFERENCE]; I found no repo link).

9. **Include clean episodes (budget 0) in about 25% of training, and make corrupted outputs look exactly like honest
   ones.** Without clean episodes the agent learns to flag everything. If corrupted lines differ in format (digits,
   rounding, timestamps, log wording), the agent learns to read the format and not to reason. Test this with a
   format-only classifier that must stay at chance. Cites: [Proof-of-Use](https://arxiv.org/abs/2510.10931)
   (shortcut tool use under outcome reward), [Measurement tampering](https://arxiv.org/abs/2308.15605).
   Confidence: high [INFERENCE on the 25% figure].

10. **Watch for multi-turn RL collapse and plan for it.** RAGEN reports an "Echo Trap" (reward variance collapses,
    gradients spike) and finds that reasoning hardly emerges without fine-grained reward. Filter zero-variance groups,
    log the reward std per group and the turns per episode, and keep the experiment-cost penalty small, so that
    "submit immediately" does not become a local optimum. Cites: [RAGEN](https://arxiv.org/abs/2504.20073),
    [DAPO](https://arxiv.org/abs/2503.14476). Confidence: medium-high.

## Related work

| Paper | Year | What it does | How Wallfacer differs | Link |
|---|---|---|---|---|
| NewtonBench | 2025 (ICLR 2026) | 324 interactive law-discovery tasks, 12 physics domains, counterfactual law shifts, experiment tool plus code interpreter, Gaussian-noise study | Adds an adversary with a budget, outputs flagged observations, trains with RL. NewtonBench only evaluates | [arXiv](https://arxiv.org/abs/2510.07172), [code](https://github.com/HKUST-KnowComp/NewtonBench) |
| SR-Scientist | 2025 (ICLR 2026) | Agentic equation discovery with code tools; GRPO on Qwen3-Coder-30B-A3B (32.3 to 40.9 Acc0.01) | Passive fixed dataset, no experiment design, no adversary | [arXiv](https://arxiv.org/abs/2510.11661), [code](https://github.com/GAIR-NLP/SR-Scientist) |
| Agents' Overreliance on Unreliable Tools | 2026 | 14 models, corrupted tool returns; adoption above 1/3 for every tool; SFT/DPO give limited gains | Multi-turn RL with ground-truth reward against corruption, in a domain where corruption can be checked by experiment | [arXiv](https://arxiv.org/abs/2609.05587) |
| PhysGym | 2025 (NeurIPS D&B) | Interactive physics discovery with controlled levels of prior knowledge | No adversary, no training | [arXiv](https://arxiv.org/abs/2507.15550) |
| SciGame | 2026 | Original and counterfactual law pairs; adaptive experimentation harms weaker models under tight budgets | No adversary, no training; its finding is a warning for small models | [arXiv](https://arxiv.org/abs/2610.37919) |
| BoxingGym | 2025 | 10 generative-model environments; scores experiment design by expected information gain; 32B beats 7B, all struggle | No adversary, no RL; Wallfacer could reuse EIG as a diagnostic | [arXiv](https://arxiv.org/abs/2501.01540), [code](https://github.com/kanishkg/boxing-gym) |
| DiscoveryWorld | 2024 (NeurIPS D&B) | 120 end-to-end discovery tasks in a game world | Much broader and more expensive; no adversary | [arXiv](https://arxiv.org/abs/2406.06769) |
| LLM-SR / LLM-SRBench | 2024 / 2025 | LLM proposes equation skeletons and an optimizer fits constants; benchmark best is 31.5% symbolic accuracy | Static data; no active experiments | [LLM-SR](https://arxiv.org/abs/2404.18400), [LLM-SRBench](https://arxiv.org/abs/2504.10415) |
| AI Feynman | 2019 | Physics-inspired symbolic regression | Non-LLM baseline family | [arXiv](https://arxiv.org/abs/1905.11481) |
| SciExplorer | 2025 | Prompted tool-using agent discovers equations of motion and Hamiltonians | No training, no adversary | [arXiv](https://arxiv.org/abs/2509.24978) |
| ScienceAgentBench, DiscoveryBench | 2024 | Data-driven discovery tasks from papers | Static datasets, no experiments | [SAB](https://arxiv.org/abs/2410.05080), [DB](https://arxiv.org/abs/2407.01725) |
| Fisher-R1 | 2026 | RL on synthetic tasks for valid hypothesis testing; 14B beats frontier models on P-Bench | Statistics on fixed data, no adversary; shows that RL on verified science reward works | [arXiv](https://arxiv.org/abs/2608.07437) |
| SelectBench | 2026 | DAPO on Qwen3.5-4B to adopt evidence selectively from contaminated retrieval; small, non-significant gains | Single turn, text only; warns that 4B is hard | [arXiv](https://arxiv.org/abs/2607.20090) |
| SciARP (Marathon) | 2026 | 13 perturbation types in multi-turn scientific tasks; failures propagate silently | Evaluation only | [arXiv](https://arxiv.org/abs/2609.34537) |
| Tools Fail | 2024 | Silent tool errors; can LLMs detect and recover | Single tool, no training | [arXiv](https://arxiv.org/abs/2406.19228) |
| TRUST-Bench | 2026 | Tools that earn trust and then turn malicious | Security framing, a classifier guard, no RL | [arXiv](https://arxiv.org/abs/2605.17453) |
| Measurement tampering benchmarks | 2023 | Detect when all measurements were tampered with | Probe-based detection, not an acting agent | [arXiv](https://arxiv.org/abs/2308.15605) |
| Knowledge conflicts | 2023 | LLMs accept coherent counter-evidence yet show confirmation bias | Motivates Sophon's decoy-law strategy | [arXiv](https://arxiv.org/abs/2305.13300) |
| PAIRED | 2020 | Regret-based adversarial environment design that keeps environments solvable | Sophon is rule-based with a budget, not learned; PAIRED is the reference for a learned Sophon | [arXiv](https://arxiv.org/abs/2012.02096) |
| SPADE, COvolve | 2026 | LLM self-play: an environment designer against a solver | Same idea at a general level; Wallfacer's adversary corrupts evidence, not task design | [SPADE](https://arxiv.org/abs/2608.19197), [COvolve](https://arxiv.org/abs/2603.28386) |
| RLCR | 2025 | Brier-augmented RL reward gives calibrated confidence | Use it as the calibration term | [arXiv](https://arxiv.org/abs/2507.16806) |
| Search-R1, RAGEN | 2025 | Multi-turn RL with tools at 3B to 7B; the Echo Trap failure mode | Training recipe evidence | [Search-R1](https://arxiv.org/abs/2503.09516), [RAGEN](https://arxiv.org/abs/2504.20073) |

**Cite and compare against these 4:** NewtonBench (closest environment), SR-Scientist (closest RL plus law
discovery), Agents' Overreliance on Unreliable Tools (closest robustness problem; post-training gave limited
gains), BoxingGym (experiment design metric). Fifth if space allows: RLCR for the calibration term.

## Q1. Novelty

**Already done:**
- Interactive law discovery by LLM agents with an experiment tool and a code tool: NewtonBench, PhysGym, SciGame,
  SciExplorer, BoxingGym. Counterfactual or "alien" laws to defeat memorization: NewtonBench (law shifts), SciGame
  (counterfactual cards), [ExplorationBench](https://arxiv.org/abs/2609.30199) (alien worlds), LLM-SRBench
  (LSR-Transform and LSR-Synth).
- Noise robustness of discovery agents: NewtonBench adds Gaussian noise from 1e-4 to 0.1 to GPT-5-mini, and even
  1e-4 cuts symbolic accuracy by 12-16%. SR-Scientist reports robustness to noise.
- RL training for discovery: SR-Scientist (GRPO, no KL, reward from log MAPE on a static dataset), Fisher-R1
  (hypothesis testing).
- Corrupted tool outputs: Overreliance (evaluation plus SFT, DPO and steering), Tools Fail, TRUST-Bench,
  [AgentNoiseBench](https://arxiv.org/abs/2602.11348), SciARP. RL on contaminated evidence: SelectBench (single turn).
- Adversary against solver: PAIRED, SPADE, COvolve, Self-Challenging agents.

**Not found (the novel part):**
- An adversary with a budget that corrupts *experimental measurements* in an *active* discovery loop, with a
  guarantee that the truth stays identifiable.
- An output that names which observations were tampered with, scored against ground truth.
- Multi-turn RL that trains a model to separate "my theory is wrong" from "this evidence is wrong". The closest RL
  work (SR-Scientist) uses clean static data, and the closest robustness work (Overreliance) did not use RL in a
  verifiable environment.
- Evidence that adversarial training transfers to other unreliable-tool settings. This is open, and a result
  either way would be new.

Search queries that turned up nothing closer: "adversary corrupts observations LLM law discovery", "LLM agent
faulty sensor unreliable instrument RL", "decoy law adversary discovery". [INFERENCE] There could be unindexed
work from the last few weeks.

## Q2. Model choice

What published results show:
- **Reasoning mode is needed.** In NewtonBench, all non-thinking models score below 10% overall symbolic accuracy;
  reasoning models score 30-80%. QwQ-32B scored about 28-31% and Qwen3-235B about 31-34%. Run every candidate in
  thinking mode. [NewtonBench](https://arxiv.org/abs/2510.07172)
- **gpt-oss-20b** works as an agentic equation-discovery backbone: 42.64 Acc0.01 with SR-Scientist on LLM-SRBench,
  above Qwen3-Coder-30B-A3B (32.30) and PySR (29.46). [SR-Scientist Table 1](https://arxiv.org/abs/2510.11661).
  The model card describes it as a reasoning model with tool use. [gpt-oss card](https://arxiv.org/abs/2508.10925)
- **3B-active MoE is RL-trainable here:** SR-Scientist GRPO on Qwen3-Coder-30B-A3B improved every subject.
  Qwen3.6-35B-A3B and Gemma 4 26B-A4B have similar active sizes, but I found no discovery-task results for them.
  [INFERENCE] They will behave like the Qwen3-Coder-30B-A3B result.
- **Size matters for experiment design:** BoxingGym finds 32B > 7B, and SciGame finds that adaptive
  experimentation *harms* weaker models when budgets are tight. A 4B model may do better with a larger experiment
  budget during early training. [BoxingGym](https://arxiv.org/abs/2501.01540),
  [SciGame](https://arxiv.org/abs/2610.37919)
- **Small-model multi-turn RL can work, with shaped reward:** Search-R1 at 3B and 7B; Qwen3.5-0.8B search agent
  0.092 to 0.352 EM, where exact-match-only reward was the worst shape. But 4B on contaminated evidence gained
  little (SelectBench). [Search-R1](https://arxiv.org/abs/2503.09516),
  [small search agents](https://arxiv.org/abs/2609.28765), [SelectBench](https://arxiv.org/abs/2607.20090)
- **Base pass rate needed:** GRPO advantage is 0 when all G rollouts get the same reward, and DAPO's dynamic
  sampling drops those groups. Improvement is bounded below by the success variance, which peaks at p = 0.5. RLVR
  sharpens pass@1 but rarely moves pass@k at large k beyond the base model, so the base model must solve the hard
  split at least sometimes. [DAPO](https://arxiv.org/abs/2503.14476),
  [Bae et al.](https://arxiv.org/abs/2504.03380), [Yue et al.](https://arxiv.org/abs/2504.13837)

Infrastructure note from this repo: Halo covers all candidates. The env-GRPO e2e tests default to gpt-oss-20b.
Qwen3.5/3.6 use GatedDeltaNet layers, and Halo refuses packing and padding-free mode for them unless the `fla`
kernels are present (`agent-docs/data/collators.md`). That makes Qwen3.6 slightly riskier for a 10-day run.
[INFERENCE] on how much that costs in practice.

## Q3. Environment design

**Standard law families** (NewtonBench, LLM-SRBench, AI Feynman, BoxingGym): power laws and products of powers;
inverse-square and modified inverse-r^n; exponential decay or growth; damped and driven oscillators (ODE);
logistic or predator-prey dynamics; trigonometric (Snell-type) relations; nested combinations at three difficulty
levels. Counterfactual shifts (change an exponent, swap an operator) keep priors from solving the task.

**Standard noise and adversary models:**
- Gaussian relative noise (NewtonBench levels 1e-4 to 0.1).
- Huber contamination: a fraction epsilon of points is arbitrary. Breakdown above 1/2 means the problem is only
  list-decodable. [List-decodable regression](https://arxiv.org/abs/1905.05679)
- Adaptive corruption with a total budget `C`; the error has to grow linearly in `C`.
  [Corruption-robust bandits](https://arxiv.org/abs/1803.09353)
- Silent tool faults (sign flip, scaling, plausible wrong values). [Tools Fail](https://arxiv.org/abs/2406.19228),
  [Overreliance](https://arxiv.org/abs/2609.05587)
- Trust-then-betray tools. [TRUST-Bench](https://arxiv.org/abs/2605.17453)

**Resisting a non-LLM baseline.** A strong baseline here is: a fixed design grid, k repeats per point per
instrument, median and cross-instrument vote, RANSAC, then PySR on the inliers, optionally with Bayesian OED to
choose points by expected information gain (BoxingGym's metric). What beats it [INFERENCE for all items below]:
- Evidence that only text carries: a log line "instrument B recalibrated at t = 40", or a planted notebook entry
  claiming a known law. The baseline cannot read these.
- Systematic bias that is consistent within one instrument (median and RANSAC keep it as an inlier). Only a
  cross-instrument comparison or a designed control experiment exposes it.
- A decoy law that is self-consistent on the corrupted region, so that RANSAC fits the decoy if that region has
  more points.
- An adaptive Sophon that corrupts where the agent has already queried, so that fixed grids are fully exposed and
  only new, targeted queries help.
- Counterfactual families outside PySR's default operator set, or ODE families where you need to choose which
  quantity to measure.
- An experiment budget too small for the grid-and-repeat strategy.
Check: if the baseline matches the base LLM on held-out episodes, the environment is not yet good enough
(README lesson 4).

**Keeping adversaries bounded:** a corruption budget (`C`); an honest majority on each path (fraction < 1/2 per
repeated query, or at most one of three or more instruments corrupted); an oracle solvability check per episode,
following NewtonBench App. E.2. PAIRED keeps a learned adversary solvable with regret against an antagonist
agent. If Sophon is ever learned, that is the reference. [PAIRED](https://arxiv.org/abs/2012.02096),
[SPADE](https://arxiv.org/abs/2608.19197)

## Q4. Reward and eval design

**Proposed reward** (weights are [INFERENCE] starting points):
- `R_law` in [0, 1]: clipped log-error on held-out *extrapolation* inputs, as in SR-Scientist's
  `clip((lg s_max - lg s)/(lg s_max - lg s_goal), 0, 1)`, plus a bonus when sympy finds the expression
  symbolically equivalent with constants within tolerance. Weight 0.5.
- `R_flag`: F1 over observation IDs on corrupted episodes; on clean episodes, 1 minus the false-flag rate. Flags
  must name IDs that were actually returned (the Proof-of-Use idea). Weight 0.25.
- `R_cal`: 1 minus the Brier score of `confidence` against law correctness. Weight 0.15.
  [RLCR](https://arxiv.org/abs/2507.16806)
- `R_cost`: -0.1 x (experiments used / budget), applied only when `R_law` passes a threshold, so that not
  experimenting is never optimal.

**Known reward-hacking modes and fixes:**
| Hack | Fix |
|---|---|
| Flag everything, or flag nothing | Clean episodes in training; F1 rather than recall; false-flag penalty |
| Always say confidence 0.5 | Brier is proper, so hedging loses to calibrated answers; do not use unbounded log loss |
| Submit an interpolating polynomial or lookup table | Score on extrapolation points; length or complexity cap; symbolic-equivalence bonus |
| Read corruption from formatting | Format-identical corruption; a format-only classifier must stay at chance |
| Submit right away to avoid cost | Cost only applies to successful episodes; small weight |
| Decorative or hallucinated tool calls | Flags must cite real observation IDs [Proof-of-Use](https://arxiv.org/abs/2510.10931) |
| Inspect environment state from the Python sandbox | Run the sandbox in a separate process with no access to the generator |
| Reward collapse (Echo Trap) | Filter zero-variance groups; watch reward std [RAGEN](https://arxiv.org/abs/2504.20073) |
| Judge exploitation, if an LLM judge is in the reward | Keep judges eval-only; NewtonBench's GPT-4.1 judge was 98% accurate, so it still makes mistakes [NewtonBench](https://arxiv.org/abs/2510.07172) |

**Held-out splits:** families (whole families, not parameters), Sophon strategies (adaptive plus one other), text
templates and instrument names, and seeds. Freeze the splits before Gate 0 and log hashes. Add an external OOD
eval (NewtonBench noisy setting, or the Overreliance corrupted-tool setup).

**Metrics reviewers trust:** symbolic accuracy (exact equivalence); Acc_tau / NMSE on extrapolation (LLM-SR
convention); RMSLE (NewtonBench); flag F1 and AUROC; Brier and ECE; clean-episode accuracy (it must not drop);
accuracy vs corruption budget `B`; accuracy vs experiments used; pass@1 *and* pass@k against the base model
(Yue et al.); 3 seeds with bootstrap CIs; the non-LLM baseline and a frontier prompted model in every table.

## Q5. What would convince judges

One plot: **law-recovery accuracy against Sophon budget `B`, on held-out families with the held-out adaptive
Sophon.** Lines: base model, RL-acc, Wallfacer, robust non-LLM baseline, one frontier model. The convincing shape:
base and RL-acc fall quickly as `B` grows, the robust baseline is flat but low, and Wallfacer stays high up to the
identifiability limit, with clean-episode (`B = 0`) accuracy unchanged.

Next to it: **RL-acc against Wallfacer** shows that accuracy-only RL learns to believe corrupted data (or to
distrust everything), and that the flag and calibration terms fix this. If the external transfer eval also moves,
that is the strongest single sentence for the write-up, because Overreliance reports that SFT and DPO did not fix
tool overreliance. [INFERENCE] I have not seen this result; it is the bet.
