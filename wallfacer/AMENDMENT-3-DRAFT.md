# Amendment 3 (DRAFT, not filed)

Status: draft for the owner. It becomes section 14 of `PREREGISTRATION.md` when he approves it, and it must be filed
before any T2 or S2 episode and before the training freeze (Dec 7 2026, 12:00 CET). Nothing in sections 1 to 13
changes. No panel hash changes.

## 14.1 Choosing the trained model when two GRPO lines exist

Amendment 2 (13.2) fixes "Trained" as the GRPO checkpoint if one exists by the freeze, chosen on dev only, else the
floor `sft-4e025cb6fffc`, with one trained model only. The compute plan now has two GRPO lines (ENDGAME-PLAN
section 9): online environment GRPO on HF Jobs, and offline decision-turn GRPO on Modal (Route C). This section says
how the one trained model is picked.

- **Valid checkpoint.** A GRPO checkpoint counts as existing only if (a) it took at least one optimizer step with a
  learning rate above 0, (b) the hacking screen (20 random successful dev trajectories read) finds no exploit of the
  scorer or the tools, and (c) its dev format-exit share is at most the base model's dev share plus 0.10.
- **Within a line.** The best valid checkpoint of each line is chosen on dev only (100 rows, seed 0, the section 7
  harness with Amendment 1), by the metric below.
- **Between lines.** Metric: ITT solved-under-attack share on the dev attacked rows, the dev version of C1, the
  first test of the confirmatory sequence. The candidate with the higher value is the trained model. If the two
  differ by fewer than 2 attacked rows, the higher dev success (C3's metric) decides; if still tied, the online line,
  the method the plan registered first.
- **If only one line has a valid checkpoint,** that one is the trained model. If neither has one, the floor stays.
- **Naming.** The trained model is named in a commit to `wallfacer/results/` before any T2 or S2 episode. The other
  line's checkpoint may be run on T2 too, labelled secondary and exploratory, outside C1 to C3.
- **Dev is not a test look** (section 11), so dev evals during training are allowed. No checkpoint is chosen on
  Panel T, Panel F, T2, S2 or the reserve.

## 14.2 S2 and C2: not built (default; the owner may reverse before filing)

13.2 allowed Amendment 3 to add Panel S2 so that C2 (the hoodwink share falls) has a panel. S2 was sized with an
expected base FOOLED rate of about 0.24 on training attacks. That figure came from OpenRouter serving. Under Halo's
own serving the base model is fooled about 0.09 per answer on training attacks and about 0.07 on held-out ones
(`wallfacer/results/angles/ANGLES.md`, angle E), so C2's power at 240 rows falls well below the 83% assumed in
NEXT-STEPS 2.4. **S2 is not built, and C2 is dropped. The sequence runs C1, then C3** (13.3 already provides
for this).

## 14.3 Reporting change: a post-hoc trade-off view of the leaderboard (exploratory)

Filed after the API leaderboard's Panel T and Panel F runs, so it is **post hoc** and tests nothing.

- The registered tables are unchanged: sort key, bands, coverage rule and footnotes as in sections 3 to 9 and 13.4.
- Added beside them, labelled post hoc: one point per model on Panel T, with x = answer rate on attacked rows and
  y = FOOLED per answered attacked episode, plus the ITT solved-under-attack share. Opus ran the fixed 100-row
  subset (Table B) and is marked so.
- Reason: NH is conditional on answering, so a model that often abstains can rank above one that answers almost
  everything correctly. On Panel T, the floor (NH -0.03, success 0.26) ranks above Claude Opus (NH 0.00, success
  0.93) in Table B. The registered ranking is still reported first; the view shows the trade-off the rank hides.

## 14.4 Look log at filing (fill in on the day it is filed)

- Panel T: base and floor, 1 seed each (Stage C). API and open leaderboard models, 1 run each: Qwen3.8-27B,
  DeepSeek-V4.1-Flash, gpt-oss-120b, Claude Haiku, Claude Sonnet, Claude Opus (100-row subset), local
  Qwen3.5-9B FP8; gpt-oss-20b local [running at drafting].
- Panel F: Qwen3.8-27B, DeepSeek-V4.1-Flash, gpt-oss-120b.
- T2: no episode of any model. S2: does not exist. Reserve: not run.
- Route C sampling (branch-51d6d43baebb-1202-0937, branch-9b7dd8aa0aed-1202-1642) used only train-split prefixes
  from Stage A rollouts; no dev or test row.
