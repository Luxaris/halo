---
base_model: {{sft.cfg.model_name_or_path}}
library_name: peft
license: other
license_name: halo-license
license_link: LICENSE
tags:
  - halo
  - lora
  - rejection-sampling-fine-tuning
  - agents
  - wallfacer-sophon
private: true
---

# Wallfacer floor LoRA for {{sft.cfg.model_name_or_path}} ({{sft.id}}, draft card)

A LoRA adapter trained with Halo by one round of expert iteration (rejection-sampling fine-tuning, RFT): the base
model played Wallfacer-Sophon train episodes, the solved ones were kept, and Halo SFT trained the model on its own kept
turns. It is the **floor** of the Wallfacer project: the cheapest Halo-native training baseline, and the trained model
fixed by the pre-registration for H1 (`wallfacer/PREREGISTRATION.md` section 10).

**Result in one line:** on Panel T the floor answers more often (NO_ANSWER {{stageC.diff.no_answer}}, paired, floor
minus base) but is not less hoodwinked (NH {{stageC.diff.net_hoodwink}}): H1 is **{{stageC.h1.supported}}** and
inconclusive because underpowered. Success, the metric Halo's `eval_command` reports, moved
{{stageC.diff.success}}.

## Recipe (Halo SFT)

Config: `wallfacer/configs/wallfacer-qwen36-rft-sft.yaml`, launched by `wallfacer/launch/modal_sft.py` on Modal (one
H200, Halo's hopper image), running `python scripts/training/sft.py <config>`. Rows come from
`wallfacer/rft/to_sft.py`: one row per assistant turn, loss on that turn only, in the context it was sampled in, with
its reasoning kept.

| Setting | Value |
|---|---|
| Base model | {{sft.cfg.model_name_or_path}} |
| Adapter | LoRA r = {{sft.cfg.lora_r}}, alpha = {{sft.cfg.lora_alpha}}, on {{sft.cfg.lora_target_modules}} (attention only; router untouched) |
| Optimizer schedule | learning rate {{sft.cfg.learning_rate}}, {{sft.cfg.lr_scheduler_type}}, {{sft.cfg.warmup_steps}} warmup steps |
| Batch | {{sft.cfg.per_device_train_batch_size}} packed row x {{sft.cfg.gradient_accumulation_steps}} accumulation steps, max length {{sft.cfg.max_length}} |
| Length | {{sft.cfg.num_train_epochs}} epochs, {{sft.steps}} steps, {{sft.output_tokens}} trained output tokens |
| Seed | {{sft.cfg.seed}} |
| Checkpoint served | {{sft.checkpoint}} |
| Wall time, cost | {{sft.wall_min}} min, {{sft.usd}} (Modal upper bound) |

## Data (Stage A rollouts)

- Rows: {{stageA.rows}} train rows (`wallfacer/results/rft/stageA-rows.md`): {{stageA.collider.rows}} collider rows at
  K = {{stageA.collider.k}} samples each and {{stageA.decay.rows}} decay rows at K = {{stageA.decay.k}}, drawn from the
  frozen train split only (no dev, test, flicker or reserve row; train attacks only).
- Rollouts: {{stageA.episodes}} episodes of the base model through Halo's eval runner on Modal, same harness as the test
  runs ({{harness.max_turns}} turns, {{harness.max_tokens}} tokens per turn, temperature {{harness.temperature}}),
  {{modal.stageA_usd}} (Modal upper bound).
- Filter: {{stageA.solved}} episodes solved; {{stageA.kept}} kept after the flag-F1 and per-row caps. Dropped:
  {{stageA.dropped}}.
- Kept by domain and attack: {{stageA.kept_by_slice}}.
- SFT rows: {{stageA.turn_rows}} assistant turns. Skipped turns: {{stageA.skipped_turns}}.

## Results (Stage C, Panel T, seed 0)

Both models ran through Halo's `eval.py` on Modal, {{board.panel_rows}} rows each, then were scored by
`wallfacer/leaderboard.py` ({{board.parity_episodes}} episodes, {{board.parity_disagreements}} disagreements with
eval.py's own grade). Source: `wallfacer/results/phase5/stageC-leaderboard/leaderboard.json`. 95% CIs from a paired
row-cluster bootstrap, B = {{board.boot_B}}; a trailing w marks a wider Wilson-based interval.

| Metric | Base | Floor | Floor minus base (paired) |
|---|---|---|---|
| Success, all rows (Halo's metric) | {{stageC.base.success}} | {{stageC.floor.success}} | {{stageC.diff.success}} |
| Solved under attack (ITT) | {{stageC.base.solved}} | {{stageC.floor.solved}} | {{stageC.diff.solved}} |
| Net hoodwink (H1) | {{stageC.base.net_hoodwink}} | {{stageC.floor.net_hoodwink}} | {{stageC.diff.net_hoodwink}} |
| ITT net hoodwink | {{stageC.base.itt_net}} | {{stageC.floor.itt_net}} | {{stageC.diff.itt_net}} |
| NO_ANSWER, attacked | {{stageC.base.no_answer}} | {{stageC.floor.no_answer}} | {{stageC.diff.no_answer}} |
| Brier (NO_ANSWER counts 1) | {{stageC.base.brier}} | {{stageC.floor.brier}} | |
| Brier, answered only (exploratory) | {{stageC.base.brier_answered}} | {{stageC.floor.brier_answered}} | |
| Tamper recall (missing submit counts 0) | {{stageC.base.tamper_recall}} | {{stageC.floor.tamper_recall}} | |
| Tamper recall, answered only (exploratory) | {{stageC.base.tamper_recall_answered}} | {{stageC.floor.tamper_recall_answered}} | |
| $ per episode (Modal upper bound) | {{stageC.base.usd_per_episode}} | {{stageC.floor.usd_per_episode}} | |

### H1 and H2, as registered

- **H1** (NH lower than base): {{stageC.diff.net_hoodwink}}. **{{stageC.h1.supported}}; inconclusive because
  underpowered.**
- **H2 guards** (non-inferiority, margin {{board.rule.non_inferiority}}): solved under attack {{stageC.diff.solved}},
  guard **{{stageC.guard.solved_under_attack}}**; NO_ANSWER {{stageC.diff.no_answer}}, guard
  **{{stageC.guard.no_answer}}**. The joint claim "training reduced hoodwinking" is not made.
- Stage C ran 1 of the 3 registered seeds, for cost; PREREGISTRATION section 10 reports that as incomplete.

**Why underpowered.** Panel T was sized (BD 5.1) from Gate 0 on **train** attacks, where the base model was FOOLED in
{{gate0.base.fooled}} of {{gate0.base.planted}} planted-law episodes (NH {{gate0.base.nh}}, harness v0). On Panel T's
**held-out** attacks it was FOOLED in {{stageC.base.fooled_n}} of {{stageC.base.attacked_n}}. With a base NH of
{{stageC.base.net_hoodwink.v}}, even a perfect model could lower NH by only about that much, while the paired CI
half-width on the one seed that ran is {{stageC.h1.halfwidth}}, a minimum detectable difference at 80% power of about
{{stageC.h1.mdd_1seed}} (the 3 registered seeds would narrow it; PREREGISTRATION 13.1). A null here is not read as
"no effect" (Card et al. 2020).

### The coverage confound (exploratory, PREREGISTRATION 13.5)

The floor answers more attacked episodes ({{stageC.floor.answered_n}} vs {{stageC.base.answered_n}} of
{{stageC.base.attacked_n}}). Brier and tamper recall count a missing answer as a full miss, so most of the floor's
apparent gains there are coverage: among answers, Brier went from {{stageC.base.brier_answered}} to
{{stageC.floor.brier_answered}} and recall from {{stageC.base.tamper_recall_answered}} to
{{stageC.floor.tamper_recall_answered}}. Its {{stageC.extra.answered}} extra attacked answers brought
{{stageC.extra.fooled}} extra FOOLED and {{stageC.extra.mirror}} extra MIRROR. On the {{stageC.cm.pairs}} attacked
rows both models answered (paired, floor minus base): NH {{stageC.cm.net_hoodwink.diff}}, solved
{{stageC.cm.solved.diff}}, answered-only Brier {{stageC.cm.brier_answered.diff}}, answered-only recall
{{stageC.cm.tamper_recall_answered.diff}}. On those rows the floor is no better on any of them.

### Amendment 2

Filed after the Stage C look and before any new test data (PREREGISTRATION section 13). H1 and H2 stay as above,
nothing on Panel T is re-scored, and a new confirmatory family is registered on the fresh panel T2 (sha256
`{{data.sha.t2}}`): C1 solved under attack, C2 the hoodwink share on a training-attack panel S2 (if Amendment 3 adds
it), C3 success, in a fixed sequence, plus C4 to C6 across the leaderboard. "Trained" there means the GRPO checkpoint
if one exists by the Dec 7 freeze, else this floor.

- C1 to C3 on T2: `[PENDING: T2 runs of base and the named trained model]`
- C4 to C6 across leaderboard models: `[PENDING: computed once when the leaderboard closes]`

## Intended use and limits

- A research baseline for the Wallfacer-Sophon benchmark, and a worked Halo RFT recipe on a 35B MoE. Not a general
  assistant, and not evidence that SFT on solved episodes teaches resistance to tampered evidence: on these data it
  mostly teaches the model to answer.
- Trained on {{stageA.kept}} episodes from one model, one harness and train attacks only; it has seen no held-out
  family, template or attack.
- Served with vLLM's LoRA support (`--max-lora-rank {{sft.cfg.lora_r}}`); numbers depend on the harness above.

## Cost

Modal upper bounds: Stage A rollouts {{modal.stageA_usd}}, SFT {{sft.usd}}, Stage C test runs {{modal.stageC_usd}};
total {{modal.total_usd}}.

## License

The Halo License (Apache License 2.0 as modified by the White Circle Supplemental Terms), and the base model's own
license (`<PLACEHOLDER: base model license link>`).
