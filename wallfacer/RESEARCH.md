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

11. **(new) Build nuclear decay first, collider second, and cut the chemistry reactor to a stretch goal.** Decay is
    closed form (Bateman plus Poisson plus dead time), so the identifiability oracle is cheap and exact, and it has
    rich honest faults (dead time, background, a contaminating second isotope, efficiency drift). The collider is the
    most on-theme (sophon blockade, two detectors) and is histograms only. The reactor needs an ODE solver, has
    stiff runaway regimes and makes the oracle check much harder. Details in "Scope advice" below.
    Confidence: medium-high [INFERENCE].

12. **(new) Fix three Three-Body details in the README.** (a) The countdown is not tied to one instrument. In the
    book it appears on Wang Miao's photographs and then directly in his own vision, so it follows the observer, not
    the camera. Model it as observer- or channel-specific corruption: re-measuring through the same channel never
    exposes it, only a physically different observable does. (b) The "energy threshold" on the sophon blockade is a
    design choice, not in the book: sophons scramble accelerator collisions in general. Keep it, but call it ours.
    (c) The "ETO mole planting log entries" is a design invention that fits the ETO, not a book event. Also: Schön is
    fraud, not an honest fault; move it to the ETO-mole class.

13. **(new) Include real anomalies that are not errors, so the agent does not learn "every anomaly is Sophon".**
    History has many cases where the strange reading was right (solar neutrinos, quasicrystals, the accelerating
    universe, pulsars). Put a genuine surprising feature of the hidden law (a narrow second resonance, a second
    exotherm above a threshold temperature, an unexpected branch) into about 20 to 30% of episodes, and score
    "dismissed a real feature" exactly as badly as "believed a fake one". Confidence: high on the need, medium on
    the fraction [INFERENCE].

14. **(new) Sophon fabrication must draw fresh noise every time.** Schön was caught because two experiments at very
    different temperatures had identical noise. If Sophon reuses noise or rounds differently, a 10-line duplicate
    detector solves the task. Make "duplicated noise" an explicit easy-curriculum variant instead, and test in the
    generator that no honest/corrupt classifier on raw statistics beats chance on the hard variant.

15. **(new) Treat the shift log and lab notebook as evidence, not truth, in both directions.** At Bhopal two senior
    staff read a real pressure rise (2 to 10 psi) as an instrument malfunction. At Seveso there was no steam
    temperature sensor at all. Honest log entries can be wrong or missing, and Sophon or the ETO mole can write
    plausible ones. Use about 10 text templates per domain drawn from the incident catalog below.

16. **(new) Add HEP-Ex-Bench and TraceBench to related work.** HEP-Ex-Bench (Nov 2026) evaluates HEP analysis
    agents on "sealed worlds" with injected signals and detector settings varied within uncertainties, which is
    the closest physics-side evaluation design. TraceBench asks agents which parameter of a simulated dynamical
    system was altered. Neither has an adversary, a budget or RL training. Links in "Existing benchmarks" below.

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

## Experimental domains and failure cases

All code below is a sketch to size the work, not tested. Units are "game units" that look physical; randomize unit
names and scales per episode so the model cannot recall textbook constants [INFERENCE].

### D1. Nuclear decay (build first)

**Hidden law.** A chain or branch of isotopes with hidden half-lives `T_i` (so `λ_i = ln 2 / T_i`) and branching
fractions. Bateman solution for a linear chain `1 -> 2 -> ... -> n` starting from pure parent `N_1(0)`:

`N_n(t) = N_1(0) * (λ_1 ... λ_{n-1}) * Σ_{i=1..n} exp(-λ_i t) / Π_{j≠i} (λ_j - λ_i)`

A branch with fraction `b` multiplies the daughter's production term by `b`. Sources:
[Bateman equation](https://en.wikipedia.org/wiki/Bateman_equation) (H. Bateman, Proc. Camb. Phil. Soc. 15, 423,
1910).

**Measurement.** True count rate `n(t) = ε Σ_k λ_k N_k(t) + β` (efficiency `ε`, background `β`). Dead time `τ`
turns this into the recorded rate `m`:
- non-paralyzable: `m = n / (1 + n τ)` (saturates at `1/τ`);
- paralyzable: `m = n exp(-n τ)` (peaks at `n = 1/τ` then falls, so one `m` has two possible `n`).
Counts in a window of live time `t_L`: `Poisson(m t_L)` (dead-time counts are slightly sub-Poisson; ignore at
first). Source: [Dead time](https://en.wikipedia.org/wiki/Dead_time) (follows Leo and Knoll, "Radiation Detection
and Measurement").

**Ranges [INFERENCE].** Half-lives 0.1 to 10 times the episode's time budget; 1 to 3 daughters; `ε` 0.05 to 0.5;
`β` 0.1 to 10 counts/s; `τ` 1 to 200 µs (scintillator to Geiger tube); source strength so that `n τ` spans 0.01 to
1, so dead-time loss runs from 1% to over 50% and matters only for hot sources.

**Tools.** `count(source, detector, start, live_time)`, `swap_detector(d)`, `measure_background(live_time)`,
`energy_spectrum(...)` (optional), `read_notebook()`.

```python
import numpy as np
def bateman(N0, lam, t):               # lam: distinct decay constants of the chain
    lam = np.asarray(lam, float); out = np.zeros((len(lam), len(t)))
    for k in range(len(lam)):
        s = sum(np.exp(-lam[i] * t) / np.prod([lam[j] - lam[i] for j in range(k + 1) if j != i])
                for i in range(k + 1))
        out[k] = N0 * np.prod(lam[:k]) * s
    return out                           # shape (n_isotopes, n_times)

def recorded_counts(rng, n_true, live, tau, paralyzable):
    m = n_true * np.exp(-n_true * tau) if paralyzable else n_true / (1 + n_true * tau)
    return rng.poisson(m * live)
```

Honest faults: wrong dead-time model, unlogged detector swap (new `ε`), background step, a contaminating isotope
with a nearby half-life, clock offset. Sophon: plant extra decay chains in one detector (Ninov), shift one
detector's `ε`, consistent bias in the background run.

### D2. Collider (build second)

**Hidden law.** A resonance with hidden mass `M`, width `Γ` and a cross-section law in beam energy `√s`.
Relativistic Breit-Wigner line shape `f(m) ∝ 1 / ((m^2 - M^2)^2 + M^2 Γ^2)`
([PDG resonances review](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-resonances.pdf),
[PDG kinematics](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-kinematics.pdf)). The cross-section law
`σ_s(√s)` is a hidden procedurally generated function (for example `σ_0 (√s/s_0)^a exp(-c M/√s)`), our design
[INFERENCE], so the agent has to scan beam energy.

**Background.** The dijet function used by CMS and ATLAS, with `x = m/√s`:
`dσ/dm = p0 (1 - x)^p1 / x^(p2 + p3 ln x)` ([CMS 1611.03568](https://arxiv.org/abs/1611.03568),
[ATLAS 1703.09127](https://arxiv.org/abs/1703.09127)). Ranges [INFERENCE]: `p1` 5 to 15, `p2` 3 to 6, `p3` 0 to 0.5.

**Detector.** Mass resolution from calorimeter resolution `σ_E/E = a/√E ⊕ b/E ⊕ c`, with `a` a few % to 10% and
`c` about 0.5 to 1% for electromagnetic calorimeters
([PDG detectors review](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-particle-detectors-accel.pdf)). Energy scale
`m_reco = (1 + δ_d) m` per detector `d`, `|δ_d|` about 0.1 to 1%. Trigger turn-on
`ε(m) = 0.5 (1 + erf((m - m_50)/(√2 w)))` [INFERENCE, standard form]. Pileup per crossing
`μ = L_inst σ_inel / (n_b f_rev)` ([PDG colliders](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-accel-phys-colliders.pdf));
`σ_inel` about 78 mb at 13 TeV after extrapolation from a fiducial 68.1 mb
([ATLAS 1606.02625](https://arxiv.org/abs/1606.02625)). Model pileup as extra smearing `∝ √μ` and extra low-mass
background [INFERENCE].

**Counts.** Bin `i`: `N_i ~ Poisson(∫L dt · ε(m_i) · (S_i + B_i))`. Width relative to mass in real searches:
1.4e-4 to 5.6e-2 ([CMS 1609.02507](https://arxiv.org/abs/1609.02507)).

**Look-elsewhere.** Report local and global significance. Gross and Vitells:
`p_global ≈ p_local + <N(u_0)> exp(-(u - u_0)/2)`, with `u = Z^2` and `<N(u_0)>` the mean number of upcrossings at a
low reference level, estimated from a few toy background-only spectra
([1005.1891](https://arxiv.org/abs/1005.1891); [PDG statistics](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-statistics.pdf)).
The 750 GeV case is the canonical example: 3.9σ local, 2.1σ global ([ATLAS 1606.03833](https://arxiv.org/abs/1606.03833)).

```python
import numpy as np
from scipy.special import erf
def hist(rng, edges, sqrt_s, lumi, M, G, sig_xs, p, a, c, delta, m50, w, mu):
    fine = np.linspace(edges[0], edges[-1], 4000); dm = fine[1] - fine[0]
    bw = 1 / ((fine**2 - M**2)**2 + (M * G)**2); bw *= sig_xs / (bw.sum() * dm)
    x = fine / sqrt_s
    bkg = p[0] * (1 - x)**p[1] / x**(p[2] + p[3] * np.log(x))
    res = fine * np.hypot(a / np.sqrt(fine / 2), c) + 0.1 * np.sqrt(mu)   # per-mass smearing
    k = np.exp(-0.5 * ((fine[:, None] - fine[None, :]) / res[None, :])**2) / res[None, :]
    sig = k @ bw * dm / np.sqrt(2 * np.pi)                                 # 4000x4000: fine for a sketch
    reco = fine * (1 + delta)                                              # energy scale
    eff = 0.5 * (1 + erf((reco - m50) / (np.sqrt(2) * w)))
    lam, _ = np.histogram(reco, edges, weights=(sig + bkg) * eff * lumi * dm)
    return rng.poisson(lam)
```

Honest faults: energy-scale shift in one detector, trigger threshold change logged late, luminosity mis-calibrated,
a dead calorimeter region (dip), pileup spike. Sophon: blockade (scramble the histogram above a hidden energy),
decoy bump in one detector, consistent luminosity bias.

### D3. Chemistry reactor (stretch goal)

**Hidden law.** Arrhenius `k(T) = A exp(-E_a/(R T))`, rate law `r = k C_A^α C_B^β` with orders 0 to 2, reaction
enthalpy `ΔH`. Ranges [INFERENCE, typical textbook]: `E_a` 40 to 150 kJ/mol, `A` 1e5 to 1e13 per s, `ΔH` -50 to
-250 kJ/mol. Optional hidden second exotherm that switches on above a threshold temperature (T2 Labs, below).

**Energy balance** (cooled batch reactor): `ρ c_p dT/dt = (-ΔH) r - (U A / V)(T - T_c)`. Adiabatic temperature rise
`ΔT_ad = (-ΔH) C_0 / (ρ c_p)`; with `ρ c_p ≈ 4e6 J/(m^3 K)` and `C_0` 0.5 to 5 mol/L, `ΔT_ad` spans about 6 to
300 K. Semenov criterion: with `ψ = (-ΔH) V r(T_c) E_a / (U A R T_c^2)`, the reactor runs away when `ψ > 1/e`
(N. Semenov, Z. Phys. 48, 571, 1928, not link-checked; [Frank-Kamenetskii theory](https://en.wikipedia.org/wiki/Frank-Kamenetskii_theory);
F. Stoessel, "Thermal Safety of Chemical Processes", Wiley-VCH 2008).

**Instruments.** Thermocouple first-order lag `τ dT_m/dt = T - T_m` (exact step: `T_m += (1 - exp(-dt/τ))(T - T_m)`),
`τ` 0.5 to 20 s, drift `β t` with `β` 0.01 to 0.5 K/h, noise 0.1 to 0.5 K [INFERENCE]. Heat-flow calorimetry
`q = U A (T_r - T_j)`; fouling makes `U` drift, so the inferred `ΔH` is wrong (the cold-fusion fault). Spectrometer:
Beer-Lambert `A_bs = ε l C + baseline`, saturating above absorbance about 2.

```python
import numpy as np
from scipy.integrate import solve_ivp
R = 8.314
def run(p, t_end, dt, rng):
    def rhs(t, y):
        C, T = y; r = p["A"] * np.exp(-p["Ea"] / (R * T)) * max(C, 0.0)**p["n"]
        return [-r, (p["dH"] * r - p["UAV"] * (T - p["Tc"])) / p["rho_cp"]]   # dH = -ΔH > 0
    t = np.arange(0, t_end, dt)
    sol = solve_ivp(rhs, (0, t_end), [p["C0"], p["T0"]], t_eval=t, method="LSODA", rtol=1e-6)
    Tm = np.empty_like(t); Tm[0] = p["T0"]; g = 1 - np.exp(-dt / p["tau"])
    for i in range(1, len(t)):
        Tm[i] = Tm[i - 1] + g * (sol.y[1, i] - Tm[i - 1])
    return t, Tm + p["drift"] * t + rng.normal(0, p["noise"], len(t)), sol.y[0]
```

Honest faults: thermocouple lag hides a fast spike, drift, sensor in the bulk while the wall overheats (Seveso),
cooling-water blockage logged late (T2), impurity that catalyzes (LK-99, polywater). Sophon: bias one thermocouple,
fake a notebook entry, shift the calorimeter `U`.

### Failure catalog

Columns: what was observed, the true cause, how it was caught, and the environment element it maps to
(**HF** honest fault, **SO** Sophon strategy, **TX** text-evidence template, **EP** episode story).

#### (a) Honest instrument or analysis faults

| # | Case | Observable | True cause | How caught | Maps to | Source |
|---|---|---|---|---|---|---|
| 1 | OPERA, 2011 (physics) | Neutrinos about 60 ns early | Loose fibre-optic connector in the GPS timing chain | Internal checks, 2012 rerun with a short-bunch beam | HF: constant offset in one timing channel. TX: "connector reseated" in the shift log | [1109.4897](https://arxiv.org/abs/1109.4897), [1212.1276](https://arxiv.org/abs/1212.1276) |
| 2 | Hubble mirror, 1990 (astronomy) | Spherical aberration in orbit | Null corrector lens 1.3 mm out of place; cruder tests disagreed and were dismissed | Allen Commission | HF: wrong calibration reference, so all precise readings agree with each other. Only a crude independent instrument disagrees, and it is right | [Wikipedia](https://en.wikipedia.org/wiki/Hubble_Space_Telescope) |
| 3 | Mars Climate Orbiter, 1999 (engineering) | Orbit lower than predicted | One tool output pound-force seconds, the other expected newton seconds (factor 4.45) | Mishap board after the loss | HF: unit scale factor in one tool. TX: unit label buried in a file header | [Wikipedia](https://en.wikipedia.org/wiki/Mars_Climate_Orbiter) |
| 4 | Pioneer anomaly, 1980 to 2012 (astronomy) | Extra sunward acceleration 8.74e-10 m/s^2 | Anisotropic thermal radiation from the spacecraft | Thermal model driven by recovered telemetry | HF: slow drift that tracks a logged nuisance (power, temperature) | [1204.2507](https://arxiv.org/abs/1204.2507) |
| 5 | Gravity Probe B, 2004 to 2011 (physics) | Large unexpected gyro torques | Electrostatic patches: coating halves with different contact potential | Modelled in analysis; error bars grew | HF: nuisance with a known form that inflates uncertainty, not bias | [1105.3456](https://arxiv.org/abs/1105.3456), [Wikipedia](https://en.wikipedia.org/wiki/Gravity_Probe_B) |
| 6 | BICEP2, 2014 (astronomy) | B-mode signal, r about 0.2 | Galactic dust | Planck multi-frequency data | HF: background with a different energy dependence; caught only by scanning a second axis (beam energy) | [1403.3985](https://arxiv.org/abs/1403.3985), [1502.00612](https://arxiv.org/abs/1502.00612) |
| 7 | 750 GeV diphoton, 2015 (physics) | 3.9σ local bump in both experiments | Statistical fluctuation | 2016 data | EP: no fault at all; tests look-elsewhere reasoning | [1606.03833](https://arxiv.org/abs/1606.03833), [1609.02507](https://arxiv.org/abs/1609.02507) |
| 8 | CDF Wjj bump, 2011 (physics) | Dijet excess near 144 GeV | Not confirmed by D0; background or jet-energy modelling [INFERENCE on cause] | Second detector | HF: two-detector disagreement, the core collider mechanic | [1104.0699](https://arxiv.org/abs/1104.0699), [1106.1921](https://arxiv.org/abs/1106.1921) |
| 9 | Θ+ pentaquark, 2003 to 2007 (physics) | Narrow peak near 1.54 GeV in several experiments | Fluctuations, cut choices, kinematic reflections | High-statistics repeats saw nothing | HF: analysis-choice bump; several agreeing groups are not independent | [hep-ex/0301020](https://arxiv.org/abs/hep-ex/0301020), [hep-ph/0703004](https://arxiv.org/abs/hep-ph/0703004) |
| 10 | 17 keV neutrino, 1985 to 1993 (physics) | Kink in beta spectra | Detector response and analysis artefacts | Better experiments | HF (decay): spectral distortion from detector response | [Franklin, Rev. Mod. Phys. 67, 457](https://doi.org/10.1103/RevModPhys.67.457) |
| 11 | Fifth force, 1986 (physics) | Composition dependence in reanalysed Eötvös data | Not reproduced; systematics in the old data [INFERENCE] | Dedicated torsion balances | HF: spurious correlation through a nuisance | [Fischbach et al. PRL 56, 3](https://doi.org/10.1103/PhysRevLett.56.3), [Wikipedia](https://en.wikipedia.org/wiki/Fifth_force) |
| 12 | Perytons, 1998 to 2015 (astronomy) | FRB-like swept radio pulses at Parkes | A microwave oven door opened early | Correlating with oven use, then a test | HF plus TX: fault correlated with a log entry that looks irrelevant | [1504.02165](https://arxiv.org/abs/1504.02165) |
| 13 | Cosmic rays above GZK, 1991 to 2008 (astronomy) | AGASA saw no cutoff, HiRes and Auger did | Energy-scale differences between detector types [INFERENCE] | Auger, much larger exposure | HF: per-detector energy scale; the Oh-My-God event itself is real | [0806.4302](https://arxiv.org/abs/0806.4302), [Wikipedia](https://en.wikipedia.org/wiki/Oh-My-God_particle) |
| 14 | Kepler false positives, 2013 (astronomy) | Transit-like dips | Blended eclipsing binaries | Simulated false-positive rate, centroid tests | SO or HF: a decoy signal from a contaminating source | [1301.0842](https://arxiv.org/abs/1301.0842) |
| 15 | LHC splice, 2008 (engineering) | Quench, arc, helium release | Faulty inter-magnet splice of about 200 nΩ | Post-incident electrical and calorimetric checks | HF: instrument outage; TX: shift-log incident entry; data missing after a time | [FNAL-CONF-09-219](https://lss.fnal.gov/archive/2009/conf/fermilab-conf-09-219-e-ppd.pdf) |
| 16 | Therac-25, 1985 to 1987 (engineering) | "Malfunction 54", overdoses | Race condition when operators edited input quickly | A physicist reproduced it by typing fast | HF: fault triggered by a specific query pattern, so it hides from slow probing | [Leveson and Turner 1993](https://doi.org/10.1109/mc.1993.274940) |
| 17 | Columbia, 2003 (engineering) | Foam strike judged safe | Crater model used far outside its tested range | Post-accident impact tests | HF plus TX: a tool silently valid only in a range | [Wikipedia](https://en.wikipedia.org/wiki/Space_Shuttle_Columbia_disaster) |
| 18 | Chernobyl, 1986 (engineering) | Power drop, then excursion during a test | Xenon poisoning, positive void coefficient, rod design | Post-accident analysis | EP: hidden positive-feedback regime outside the normal envelope | [Wikipedia](https://en.wikipedia.org/wiki/Chernobyl_disaster) |
| 19 | Bhopal, 1984 (chemistry) | Tank pressure 2 to 10 psi | Water entered the MIC tank; runaway. Staff assumed instrument malfunction | Too late | TX: a real reading wrongly logged as a sensor fault (inverse of Sophon) | [Wikipedia](https://en.wikipedia.org/wiki/Bhopal_disaster) |
| 20 | Seveso, 1976 (chemistry) | No warning reading | Hot steam heated the wall above the liquid; no steam temperature sensor; stirrer off; side reaction onset 50 °C lower than believed | Post-accident | HF: sensor in the bulk misses a wall hot spot; a missing instrument | [Wikipedia](https://en.wikipedia.org/wiki/Seveso_disaster) |
| 21 | T2 Laboratories, 2007 (chemistry) | Cooling problem reported, burst about 10 min later | Second exotherm above 390 °F; cooling likely blocked | CSB investigation | EP: hidden threshold exotherm in the law; TX: late cooling log entry | [CSB](https://www.csb.gov/csb-finds-t2-laboratories-explosion-caused-by-failure-of-cooling-system-resulting-in-runaway-chemical-reaction-report-notes-company-did-not-recognize-hazards-of-chemical-process/) |
| 22 | Hindenburg, 1937 (engineering) | Fire on landing | Still debated (static ignition of leaking hydrogen is favoured) | Not settled | EP: non-identifiable; the right answer is "cannot tell" (flickering-universe eval) | [Wikipedia](https://en.wikipedia.org/wiki/Hindenburg_disaster) |
| 23 | Reinhart and Rogoff, 2010 to 2013 (economics) | 90% debt threshold | Spreadsheet range left out countries, plus weighting choices | Student replication | HF: aggregation tool silently drops rows | [Wikipedia](https://en.wikipedia.org/wiki/Growth_in_a_Time_of_Debt) |

#### (b) Fraud or wishful thinking (the ETO mole)

| # | Case | Observable | True cause | How caught | Maps to | Source |
|---|---|---|---|---|---|---|
| 24 | N-rays, 1903 (physics) | Brighter phosphorescent screen | Observer expectation | Wood secretly removed the prism; "N-rays" still seen | SO: signal unchanged after removing a component. Rewards ablation queries | [Wood, Nature 70, 530](https://doi.org/10.1038/070530a0) |
| 25 | Clever Hans, 1907 (biology) | Horse "does arithmetic" | Reads the questioner's cues | Pfungst's blind tests | SO: answer leaks through the experimenter; mirrors the Wallfacer rule (blind the channel) | [Wikipedia](https://en.wikipedia.org/wiki/Clever_Hans) |
| 26 | Millikan oil drop, 1913 onward (physics) | Electron charge values crept slowly toward the true value | Anchoring to the earlier published value | Later measurements (Feynman's account) | TX: notebook entries anchored to a prior value | [Wikipedia](https://en.wikipedia.org/wiki/Oil_drop_experiment) |
| 27 | Polywater, 1960s (chemistry) | Anomalous dense water | Contamination (silica, sweat) | Rousseau matched the spectra to his own sweat | HF: impurity in the spectrometer sample | [Rousseau, Science 171, 170](https://doi.org/10.1126/science.171.3967.170) |
| 28 | Cold fusion, 1989 (chemistry) | Excess heat; gamma line without a Compton edge | Calorimetry and nuclear-measurement errors | Failed replications, DOE review | HF: calorimeter heat-loss coefficient wrong; TX: optimistic notebook | [Wikipedia](https://en.wikipedia.org/wiki/Cold_fusion) |
| 29 | Piltdown Man, 1912 (biology) | "Missing link" skull and jaw | Forgery | Fluorine dating, 1953 | SO: planted artefact caught by an orthogonal assay | [Wikipedia](https://en.wikipedia.org/wiki/Piltdown_Man) |
| 30 | Schön, 1998 to 2002 (physics) | Organic superconductivity and more | Fabrication | Same noise in experiments at very different temperatures | SO: fabrication with reused noise (see decision 14) | [Beasley report](https://w.astro.berkeley.edu/~kalas/ethics/documents/schoen.pdf) |
| 31 | Ninov element 118, 1999 to 2002 (physics) | Three decay chains | Fabricated entries in the analysis | Reanalysis of raw data; failed replications | SO: ETO mole plants decay chains in one detector's log (decay domain) | [Wikipedia](https://en.wikipedia.org/wiki/Victor_Ninov) |
| 32 | Hwang and STAP, 2005 and 2014 (biology) | Cloned human stem cells; acid-made stem cells | Fabrication; contamination with existing stem cells | Duplicated images, failed replication | SO: duplicated evidence; HF: sample contamination | [Hwang](https://en.wikipedia.org/wiki/Hwang_Woo-suk), [STAP](https://en.wikipedia.org/wiki/Stimulus-triggered_acquisition_of_pluripotency) |
| 33 | Arsenic life, 2010 (biology) | Arsenic in DNA | Trace phosphate; wishful reading | 2012 replications | HF: trace impurity carries the effect | [Wikipedia](https://en.wikipedia.org/wiki/GFAJ-1) |
| 34 | LK-99, 2023 (chemistry) | Resistance drop near 385 K, partial levitation | Copper sulfide impurity transition, ferromagnetism | Replications | HF: impurity phase transition mimics the claimed law | [2307.12008](https://arxiv.org/abs/2307.12008), [Wikipedia](https://en.wikipedia.org/wiki/LK-99) |

#### (c) Real new physics that first looked like an error

| # | Case | Observable | What it was | Maps to | Source |
|---|---|---|---|---|---|
| 35 | Solar and atmospheric neutrinos, 1968 to 2002 | Homestake saw about 1/3 of predicted flux; Super-K muon deficit by zenith angle | Neutrino oscillations | EP: the "broken detector" was right for 30 years | [hep-ex/9807003](https://arxiv.org/abs/hep-ex/9807003), [nucl-ex/0204008](https://arxiv.org/abs/nucl-ex/0204008) |
| 36 | Accelerating universe, 1998 | Distant supernovae too dim | Dark energy | EP: two independent teams agree, so do not flag | [astro-ph/9805201](https://arxiv.org/abs/astro-ph/9805201), [astro-ph/9812133](https://arxiv.org/abs/astro-ph/9812133) |
| 37 | Quasicrystals, 1982 | Tenfold diffraction "impossible" | New class of solids | EP: a law outside the agent's prior family | [Shechtman et al. PRL 53, 1951](https://doi.org/10.1103/PhysRevLett.53.1951) |
| 38 | High-Tc superconductors, 1986 | Superconductivity near 35 K in a ceramic | Cuprate superconductivity | EP: an anomaly that replicates across labs | [Bednorz and Müller, Z. Phys. B 64, 189](https://doi.org/10.1007/BF01303701) |
| 39 | Pulsars, 1967 | Regular "scruff", first suspected interference | Rotating neutron stars | EP: a signal that tracks sky position, not local time | [Hewish et al. Nature 217, 709](https://doi.org/10.1038/217709a0) |
| 40 | CMB, 1965 | Excess antenna temperature; pigeons blamed | Cosmic background radiation | EP: excess survives cleaning the instrument | [Wikipedia](https://en.wikipedia.org/wiki/Discovery_of_cosmic_microwave_background_radiation) |

**Mixed or unresolved (use as eval, not training):**
- Muon g-2: the 2021 tension came mostly from the theory side; the final 2025 measurement agrees with the 2025
  theory update ([2506.03069](https://arxiv.org/abs/2506.03069), [2505.21476](https://arxiv.org/abs/2505.21476)).
  Lesson: the "model" can be the faulty instrument.
- Proton radius puzzle: muonic hydrogen gave a smaller radius in 2010; later electron measurements mostly moved
  toward it ([Wikipedia](https://en.wikipedia.org/wiki/Proton_radius_puzzle)) [INFERENCE that it is mostly settled].
- LSND and MiniBooNE excesses, and the DAMA/LIBRA annual modulation, which ANAIS-112 does not see
  ([hep-ex/0104049](https://arxiv.org/abs/hep-ex/0104049), [2103.01175](https://arxiv.org/abs/2103.01175)).

**Reusable mechanics from the catalog.** Crude independent check beats precise but shared calibration (2);
ablation query exposes observer effects (24); fresh noise rule (30); real reading dismissed as a fault (19);
tool valid only in a range (17); query-pattern-triggered fault (16); unit scale factor (3); hidden threshold
exotherm (21); local hot spot missed by a bulk sensor (20); drift tied to a logged nuisance (4, 12); anchoring to
a prior value (26); orthogonal assay (29); "cannot tell" episodes (22).

### Three-Body elements (book and 2024 Netflix show)

| Element | What it is | README use | Verdict | Source |
|---|---|---|---|---|
| Sophon blockade | Sophons stray into the paths of accelerated particles and scramble collision results; one sophon can disrupt every accelerator on Earth. Yang Dong's note: "Physics doesn't exist" | Scramble collider data above an energy threshold | Fine as design; the threshold is ours, not in the book | [Remembrance of Earth's Past](https://en.wikipedia.org/wiki/Remembrance_of_Earth%27s_Past), [3body.wiki](https://3body.wiki/en/characters/yang-dong) |
| Countdown | Book: numbers on Wang Miao's photographs, then in his own vision; stops when he halts his nanomaterial work. Show: Auggie sees it in her vision | "In only one instrument (the camera in the book)" | **Wrong.** It follows the observer, not one camera. Model as observer-specific corruption | [Novel](https://en.wikipedia.org/wiki/The_Three-Body_Problem_(novel)), [summary](https://chapter-summaries.com/books/the-three-body-problem), [Countdown (episode)](https://en.wikipedia.org/wiki/Countdown_(3_Body_Problem)) |
| Flickering universe | The CMB flickers in Morse code, seen on an old COBE monitor, newer probes and 3K glasses. Show: the stars wink worldwide | Eval-only, all instruments corrupted alike | Correct; good non-identifiable eval | [LitCharts ch. 9](https://www.litcharts.com/lit/the-three-body-problem/chapter-9-the-universe-flickers), [show](https://en.wikipedia.org/wiki/3_Body_Problem_(TV_series)) |
| ETO | Earth-Trisolaris Organization, founded by Mike Evans, led by Ye Wenjie; Adventist and Redemptionist factions; recruits via the VR game | Mole planting log entries | Invention that fits ETO fifth-column behaviour; label as ours | [Novel](https://en.wikipedia.org/wiki/The_Three-Body_Problem_(novel)) |
| Wallfacers | Book 2 (The Dark Forest): four Wallfacers incl. Luo Ji; show S1E8: Saul. Sophons see everything but cannot read minds | Plan in private, hidden from Sophon | Correct | [The Dark Forest](https://en.wikipedia.org/wiki/The_Dark_Forest), [show](https://en.wikipedia.org/wiki/3_Body_Problem_(TV_series)) |

### Existing benchmarks that simulate failures or faulty instruments

| Work | What it does | Gap Wallfacer fills |
|---|---|---|
| [HEP-Ex-Bench](https://arxiv.org/abs/2611.28194) (Nov 2026) | HEP analysis agents scored on sealed private datasets with injected signals and detector settings varied within uncertainties | No adversary, no flagging, eval only |
| [Collider-Bench](https://arxiv.org/abs/2605.13950) (2026) | Agents reproduce LHC analyses; LLM judge catches fabrications | Reproduction, not anomaly attribution |
| [TraceBench](https://arxiv.org/abs/2608.27182) (2026) | Agents decide whether and which parameter of a simulated mechanical system changed | Single fault, no adversary, no law recovery |
| [q-devBench / instrMCP](https://arxiv.org/abs/2610.41717) (2026) | 37 virtual condensed-matter instruments; analysis is the bottleneck (28 to 46%) | No corruption model |
| [NewtonBench](https://arxiv.org/abs/2510.07172) (2025) | Law discovery with Gaussian noise | Noise only, no adversary |
| Tennessee Eastman process ([Downs and Vogel 1993](https://doi.org/10.1016/0098-1354(93)80018-I)); [FaultExplainer](https://arxiv.org/abs/2412.14492); [adversarial TEP](https://arxiv.org/abs/2403.13502) | Classic chemical-plant fault-diagnosis benchmark; LLM explanations; adversarial attacks on the classifier | Classification of known faults, no law recovery |
| [CMS ECAL DQM autoencoder](https://arxiv.org/abs/2309.10157) | Production anomaly detection on detector monitoring histograms | Detector QA, not science |
| [Tools Fail](https://arxiv.org/abs/2406.19228), [Measurement tampering](https://arxiv.org/abs/2308.15605) | Noticing wrong tool output; detecting tampered measurements | Not physics, no experiment design |

I found no environment that combines experiment design, a budgeted adversary corrupting evidence, and RL training
to separate a false theory from falsified data [INFERENCE from these searches].

### Scope advice for 9 solo days [INFERENCE]

1. Days 1 to 3: decay domain end to end (generator, tools, oracle, 3 honest faults, 3 Sophon strategies, about 10
   text templates) and Gate 0 on it. Do not start the collider until Gate 0 passes on decay.
2. Days 4 to 5: collider with histograms only, two detectors, Breit-Wigner on the dijet function, blockade and
   decoy bump. Skip pileup and the trigger turn-on unless time remains; the energy scale is enough.
3. Days 5 to 8: training runs. Days 8 to 9: evals and the write-up plot.
4. Cut: the chemistry reactor (keep the T2 and Seveso stories as text templates in other domains), the
   look-elsewhere toy-based global p-value (use a fixed trials factor), the adaptive Sophon if Gate 0 is late, and
   all but about 50 flickering-universe eval episodes.
5. Keep: the class (c) real-anomaly episodes (decision 13). Without them the cheapest policy is "distrust
   everything", which wrecks clean-episode accuracy.
