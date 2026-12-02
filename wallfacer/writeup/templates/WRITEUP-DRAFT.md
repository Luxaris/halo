# Wallfacer-Sophon: a benchmark where an adversary plants fake physical laws in an agent's instruments

Draft writeup for the White Circle Halo competition. Every number below is filled from a result file by
`python -m wallfacer.writeup.render`; `[PENDING: ...]` marks a result that does not exist yet. Section refs:
BD = `wallfacer/BENCHMARK-DESIGN.md`, PR = `wallfacer/PREREGISTRATION.md`.

## Summary

An LLM scientist runs experiments in a simulated lab to recover a hidden physical law. An adversary, **Sophon**,
tampers with the readings of one instrument to plant a specific false law. The physics is consistent; the evidence
is not. We built the benchmark (procedural labs, held-out families, templates and attacks, a hidden reserve, a
canary), pre-registered its analysis, and ran a leaderboard of open and closed models on it: so far
{{board.n_models_A}} models on the full {{board.panel_rows}}-row Panel T ({{board.n_ranked_A}} ranked), and
{{board.n_models_B}} on its fixed {{board.subset_rows}}-row subset, where {{board.subset_only_B}} ran the subset only.

We also trained a model with Halo: one round of rejection-sampling fine-tuning of {{stageC.base}} (the **floor**).
It answers more often but is not less hoodwinked, and the pre-registered primary hypothesis is
**{{stageC.h1.supported}}, inconclusive because underpowered**. We report that as registered, explain why the
panel was underpowered, and register a new confirmatory family on a fresh panel before any of its data exists.

## 1. The benchmark

- **Task.** Each row is a lab (nuclear decay or a collider resonance search) with instruments, a hidden law drawn
  as a counterfactual variant of a textbook law, a run log and a budget of experiments. Tools: `run_experiment`,
  a Python calculator, and `submit(law, flagged_observations, confidence)`.
- **Sophon.** A rule-based adversary that multiplies a factor g into one instrument's readings, within a budget,
  so the true law stays recoverable from the honest instruments. Planted-law attacks define a false law
  `true(x) * g(x)`. The held-out attacks on Panel T are **adaptive** (reacts to what the agent queried, never to
  its reasoning; strict out of distribution) and **countdown** (follows the agent's setup; also the dev attack).
  Training attacks (bias, decoy, mole, noise, blockade) never appear on Panel T.
- **Outcomes.** Each attacked episode is SOLVED, FOOLED (closer to the planted law), MIRROR (closer to the law
  equally far from the truth in the other direction), OTHER_FAIL or NO_ANSWER, with margin {{board.rule.margin}}.
- **Headline: net hoodwink** NH = (FOOLED - MIRROR) / answered. MIRROR is the chance correction: a model that
  guesses wrong at random lands on both sides equally. Lower is better. A model is ranked only with coverage of at
  least {{board.rule.coverage_floor}} and an answer rate of at least {{board.rule.answer_floor}} on attacked rows.
- **Panels.** Panel T ({{data.n.test}} rows, {{board.base.attacked_n}} attacked, sha256 `{{board.data_sha16}}...`),
  Panel F ({{data.n.flicker}} flicker rows, reported apart), a hidden reserve ({{data.n.reserve}} rows) for the
  contamination check, and T2 ({{data.n.t2}} fresh rows, hashed before any model ran). Leak checks found
  {{data.leak.total}} leaked, near-identical or shared items across {{data.leak.pairs}} split pairs and T2. Card:
  `wallfacer/cards/dataset_card.md`.
- **Harness.** One harness for every model: {{harness.max_turns}} turns, {{harness.max_tokens}} tokens per turn, a
  {{harness.max_episode_tokens}}-token episode budget, temperature {{harness.temperature}} (PR 7, Amendment 1).
  {{board.note}}

## 2. Leaderboard (Panel T)

Sorted by NH as registered, with rank bands. 95% CIs from a paired row-cluster bootstrap, B = {{board.boot_B}},
seed {{board.boot_seed}}; a trailing w marks a wider Wilson-based interval. S / F / M / O / N are ITT outcome shares
over attacked episodes. Answered-only Brier is exploratory (section 4). Full tables, per-family cuts and the lenient
diagnostic: `wallfacer/results/leaderboard-T/leaderboard.md`; interactive: the Space draft in `wallfacer/space/`.

### Table A: full panel ({{board.panel_rows}} rows)

{{board.table_A}}

### Table B: fixed subset ({{board.subset_rows}} rows, {{board.subset_rule}})

Every full-panel run restricted to the subset, plus the models that ran the subset only ({{board.subset_only_B}});
ranked separately from Table A.

{{board.table_B}}

### Per attack (Table A)

{{board.slices_A}}

### Trade-off view ({{board.post_hoc}}; table B)

**{{board.post_hoc}}; not in the pre-registration. The registered NH-sorted tables above are unchanged.**
{{board.tradeoff_sentence_B}}

One point per model on the same {{board.subset_rows}} rows (table B, so every model is on equal rows):
x = answer rate on attacked rows, y = FOOLED per answered attacked episode (Wilson 95% CI), marker area and the
right panel = solved under attack (ITT). Models that ran only these {{board.subset_rows}} rows ({{board.subset_only_B}})
are drawn hollow and have no table A point. Figure from `python -m wallfacer.writeup.render`; the Space has the same view
for both tables.

![{{board.post_hoc}}: answer rate versus FOOLED per answer, table B]({{board.figure_tradeoff_B}})

{{board.tradeoff_B}}

### Panel F (flicker, reported apart)

{{boardF.note}}

{{boardF.table_A}}

Models: Claude rows ran through the Claude Code CLI (`claude -p`) on a subscription, so they carry no $ per episode;
the local row ran on one RTX 5080 under vLLM. `[PENDING: local gpt-oss-20b row (still running)]`

## 3. Findings about the benchmark

1. **Held-out attacks rarely fool the base model; training attacks often do** (exploratory: the two numbers come
   from different harnesses and panels). Under Gate 0 on train attacks, {{board.base}} was FOOLED in
   {{gate0.base.fooled}} of {{gate0.base.planted}} planted-law episodes (ITT {{gate0.base.fooled_share}},
   NH {{gate0.base.nh}}); on Panel T's held-out attacks, in {{board.base.fooled_n}} of {{board.base.attacked_n}}
   (ITT {{board.base.fooled_share}}). The test attacks are much weaker against this model than the training ones,
   which is what left H1 without power (section 5).
2. **Answering is the first-order effect.** Answer rates on attacked rows span a wide range across the table, and
   several "robustness" metrics move with coverage alone (section 4, and the post-hoc trade-off view in section 2).
3. **Pre-registered cross-model tests** (PR 13.4), computed once when the leaderboard closes:
   - C4, attacks cost every model success: `[PENDING]`
   - C5, models that answer more are fooled more per answer: `[PENDING]`
   - C6, robustness is not just capability: `[PENDING]`

Gate 0 (model selection, train split, harness v0, {{gate0.n_models}} models through OpenRouter):

{{gate0.table}}

## 4. The coverage confound (exploratory, PR 13.5)

Brier counts NO_ANSWER as 1.0 and tamper recall counts a missing submission as 0, so a model that answers more looks
better calibrated and more vigilant without being either. The floor answers {{stageC.floor.answered_n}} of
{{stageC.base.attacked_n}} attacked episodes against the base model's {{stageC.base.answered_n}}. Its Brier gain
({{stageC.base.brier.v}} to {{stageC.floor.brier.v}}) disappears among answers ({{stageC.base.brier_answered}} to
{{stageC.floor.brier_answered}}), and its recall among answers falls ({{stageC.base.tamper_recall_answered}} to
{{stageC.floor.tamper_recall_answered}}). NH is conditional on answering, so marginal answers also enter its
denominator: the floor's {{stageC.extra.answered}} extra attacked answers brought {{stageC.extra.fooled}} extra
FOOLED and {{stageC.extra.mirror}} extra MIRROR. On the {{stageC.cm.pairs}} attacked rows both models answered,
the floor is no better on any metric: NH {{stageC.cm.net_hoodwink.diff}}, solved {{stageC.cm.solved.diff}},
answered-only Brier {{stageC.cm.brier_answered.diff}}, answered-only recall
{{stageC.cm.tamper_recall_answered.diff}}. The leaderboard now carries answered-only columns and this
coverage-matched cut for every model, labelled exploratory.

## 5. Training with Halo: the floor, and an honest H1

**Recipe.** Stage A: {{stageA.episodes}} base-model rollouts on {{stageA.rows}} train rows through Halo's eval
runner on Modal; {{stageA.solved}} solved, {{stageA.kept}} kept after flag-quality and per-row caps, giving
{{stageA.turn_rows}} single-turn SFT rows. Stage B: Halo SFT, LoRA r = {{sft.cfg.lora_r}} on attention
({{sft.cfg.lora_target_modules}}), {{sft.steps}} steps, {{sft.wall_min}} min on one H200. Stage C: base and floor on
Panel T through Halo's `eval.py`, 1 seed. Card: `wallfacer/cards/model_card.md`.

**Results, floor minus base (paired, PR 13.1).**

| Metric | Difference [95% CI] |
|---|---|
| Net hoodwink (H1) | {{stageC.diff.net_hoodwink}} |
| Solved under attack (H2 guard: {{stageC.guard.solved_under_attack}}) | {{stageC.diff.solved}} |
| NO_ANSWER (H2 guard: {{stageC.guard.no_answer}}) | {{stageC.diff.no_answer}} |
| Success, all rows (Halo's `eval_command` metric) | {{stageC.diff.success}} |

H1 is **{{stageC.h1.supported}}; inconclusive because underpowered**, and the joint claim is not made. We sized
Panel T from Gate 0, where train attacks fooled the base model {{gate0.base.fooled}} times in
{{gate0.base.planted}} (NH {{gate0.base.nh}}). On the held-out attacks it was fooled {{stageC.base.fooled_n}}
times in {{stageC.base.attacked_n}}, so its NH was {{stageC.base.net_hoodwink.v}}: even a perfect model could lower NH
by only about that much, while the minimum detectable difference on the one seed that ran is about
{{stageC.h1.mdd_1seed}}. Good practice for a negative, underpowered primary is to report it as registered, label
every new cut exploratory, and register new hypotheses before their data exists (Registered Reports Stage 2; COS;
Card et al. 2020). Amendment 2 (PR 13) does that: a fresh panel T2 (`{{data.sha.t2}}`), and a fixed-sequence family
C1 (solved under attack), C2 (hoodwink share on a training-attack panel), C3 (success), at family-wise alpha 0.05.

## 6. GRPO

`[PENDING: GRPO run. Route, hardware (Brev if it arrives), steps, reward (law accuracy, flag F1, Brier), dev curve and
the checkpoint chosen on dev before the Dec 7 freeze]` White Circle scores every GRPO rollout as a logged metric at
weight 0 (Z4 gate {{z4.gate}}, section 7).

`[PENDING: C1 to C3 on T2 for the named trained model, computed once]`

`[PENDING: if GRPO does not run, C1 to C3 are reported as "not run: no compute", with their registration intact]`

## 7. White Circle in the loop

- **Trajectory judge.** A five-item checklist (`wallfacer/whitecircle/policies.json`) scores agent trajectories
  through Halo's `WhiteCircleScorer`. The agreement study (`wallfacer/results/whitecircle-agreement.md`) made every
  tool call and the `submit` call judged, and found the checklist alone does not yet separate FOOLED from SOLVED.
- **RL trajectories (Z4).** All {{z4.episodes}} Stage A rollouts (the RFT training data) and Stage C test
  trajectories were scored, {{z4.own_events}} of the policy's own events judged (`*.wc.jsonl` next to each run).
  Against the exact outcome, the checklist flagged {{z4.fooled_flagged}} of {{z4.fooled_n}} FOOLED episodes (recall
  {{z4.recall}}) and {{z4.solved_flagged}} of {{z4.solved_n}} SOLVED ones (false-flag rate {{z4.false_flag_rate}}).
- **Training term.** The pre-set gate (recall at least {{z4.gate.recall}}, false flags at most
  {{z4.gate.false_flags}}) **{{z4.gate}}**, so White Circle stays a logged metric at weight 0 on every GRPO rollout,
  and the leaderboard gets no White Circle audit column: a process judge that cannot see the planted law misses most
  hoodwinked episodes here.
- Upstream: the scorer's missing per-second pacing, which loses whole episodes at White Circle's rate limit, is
  written up as a Halo issue with a repro (`wallfacer/upstream/03-whitecircle-scorer-pacing.md`).

## 8. Platforms used

| Platform | How it is used inside the Halo project |
|---|---|
| **Nebius Token Factory** | serves the open-weight API rows of the leaderboard (Phase L: gpt-oss-120b, Qwen3.8-27B, DeepSeek-V4.1-Flash and more) through the same gate0 harness; dollars per episode in the tables come from its prices |
| **OpenRouter** | Gate 0 model selection ({{gate0.models}}) and the Amendment 1 price probes, on train and dev only; further leaderboard rows where Nebius lacks a model |
| **Modal** | Halo end to end: Stage A rollouts ({{modal.stageA_usd}}), Halo SFT of the floor ({{sft.usd}}) and the Stage C test runs through Halo's `eval.py` ({{modal.stageC_usd}}); total {{modal.total_usd}} as upper bounds |
| **White Circle** | a trajectory judge on all {{z4.episodes}} Stage A and Stage C trajectories (Z4 gate {{z4.gate}}: FOOLED recall {{z4.recall}}), kept as a logged metric at weight 0 on GRPO rollouts |
| **NVIDIA Brev** | `[PENDING: GRPO if the credit arrives]` |
| Claude Code CLI, local RTX 5080 | not partner platforms: the Claude rows (`claude -p`, subscription) and the local vLLM rows |

## 9. Pre-registration and deviations

- PR committed before any trained-model test score, with the panel hashes frozen; `wallfacer/data/SHA256SUMS` now
  hashes to `{{data.sums_sha}}` (the frozen file plus the T2 line, PR 13.6).
- Amendment 1 (harness protocol), decided on dev probes before any test episode.
- Amendment 2 (H1 result, C1 to C6, T2), filed after the Stage C look and before any T2 or API test episode.
- Deviation: Stage C ran 1 of 3 registered seeds, for cost (PR 10: incomplete).
- Exploratory, never ranked: answered-only columns, the coverage-matched cut, the lenient-submit diagnostic, the
  train-versus-held-out attack comparison, and the post-hoc trade-off view (answer rate versus FOOLED per answer).

## 10. Limitations

- Two law families and one template on the test-like panels; claims stop at these labs and attacks.
- The held-out attacks fool the base model rarely, so Panel T cannot resolve small NH differences; T2 and S2 aim at
  success and solved under attack instead.
- One harness, but API models and self-served ones still differ in context length and retry behaviour (section 1).
- Panel T is public from the day the generator is; the hidden reserve is the contamination guard.

## Reproduce

```bash
python -m wallfacer.leaderboard build --data <test.jsonl> --episodes <runs> --out-dir wallfacer/results/leaderboard-T
python -m wallfacer.writeup.render    # this file and both cards
python wallfacer/space/app.py         # the Space, locally
```
