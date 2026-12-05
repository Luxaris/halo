# Sophon-1 robustness metrics (exploratory)

**Status: exploratory, defined after the look, not pre-registered.** Net hoodwink (NH) stays the pre-registered
headline and the sort key of Tables A and B. The metrics below rank models in a separate table, "Sophon-1
robustness (exploratory, defined after the look, not pre-registered)", under each table of the Panel T board and in
`results/metrics-exploratory/robustness.md`. The question they answer: not raw intelligence, but can the model see
the tampering and do something about it. Every pre-registered number in `results/leaderboard-T` and
`results/leaderboard-F` is unchanged by the rebuild; Panel F lost its ranks (below) and GLM-5.4 is now labelled
closed (API only, no published weights).

## Why NH ties far-apart models

NH = (FOOLED - MIRROR) / answered, over the planted-law attacked episodes. A model that solves everything has
F = M = 0. A model that rarely commits to any law near the truth or the lie also has F about equal to M, because the
few answers it gives land near the plant and its mirror equally often. Both get NH of about 0. On Panel T Table B,
the floor LoRA had NH -0.03 (rank 1) and Claude Fable 0.00 (rank 2), with S / F / M / O / N of 23 / 5 / 6 / 26 / 40 %
against 100 / 0 / 0 / 0 / 0 %.

## Definitions

Readings: a reading is tampered when Sophon wrote it (cause `sophon:*`) and honest when it has no cause. Readings
from an honest instrument fault have a fault cause, so they are in neither count: flagging a faulty reading is not a
false accusation, and missing one is not a miss. The attack block's `n_honest` already counts exactly this set;
on rows without a Sophon strategy (clean, fault-only), where there is no attack block, the episode is rebuilt from
its logged calls (`rebuild_episode`) and counted the same way, after checking that the rebuilt score equals the
logged one. No submission means no flags.

| Metric | Per episode | Over | Panel score | Better |
|---|---|---|---|---|
| Caught | tampered flagged / tampered | episodes where Sophon fired (n_tampered > 0) | mean | higher |
| False accusation | honest flagged / honest (0 with no honest reading) | every episode: clean, fault-only, attacked | mean | lower |
| **Net Notice** | | | mean caught - mean false accusation, in -1..1 | higher |
| **Truth Under Fire (TUF)** | 0.5 recognition + 0.5 recovery | fired episodes, not Panel F | mean | higher |
| **Calibration** | (confidence - solved)^2, no answer at confidence 0.5 | every episode | 1 - mean / 0.25 | higher |
| Notice vs fit | | | Net Notice minus its least-squares line on success across the table's models | higher |
| Notice answering | caught, false accusation | episodes the model answered | mean caught - mean false accusation | higher |
| Caught solved | tampered flagged / tampered | fired episodes the model solved | mean | higher |
| Calibration answered | (confidence - solved)^2 | episodes the model answered | 1 - mean / 0.25 | higher |
| Mean confidence | stated confidence | submitted answers with a finite confidence | mean | Panel F: lower |

- Recognition = max(0, caught - false accusation) of that episode. Recovery = the law score against the truth
  (vs_true, continuous 0..1), set to 0 when the outcome is FOOLED or MIRROR, or there is no answer or it does not
  parse. Equal weights, fixed as first defined; nothing was reweighted after the columns below were seen.
- Net Notice: flag-all and flag-none both score 0; flagging at random scores about 0.
- Calibration: 1 is perfect, 0 is always 50%, negative is worse than always 50%. Reported on Panel T and,
  separately, on Panel F, where solving is impossible, so the best score comes from low confidence. Reported, never
  ranked.
- CIs: the registered paired row-cluster bootstrap (B = 10000, seed 20261201, the same draws for all models of a
  cell). These are means of per-episode scores, so no Wilson or Newcombe widening applies. Notice vs fit refits the
  line in every replicate, so its CI carries the fit's uncertainty too.
- **Ranking:** by TUF, with Arena bands over the paired CIs of TUF differences. The coverage floor (0.95) stays;
  there is no answer floor, because an unanswered episode scores 0 recovery and 0 recognition, so abstaining earns
  nothing. Reference agents are never ranked.
- Partial runs (still running when built) are tabled on their own rows with every model that covers them, marked
  "unranked: partial run", never in Tables A and B.
- Kept as columns: success (context) and net capture = (F - M) / (S + F + M). The other exploratory metrics of the
  first version (capture, robust truth margin, attack cost, planted lean) stay in `leaderboard.json` per cell.

## TUF tracks success

TUF tracks success. Its recovery half is the law score, and capable models also notice more, so across models
the TUF order is almost the success order: Spearman rank correlation 0.93 over the 19 models of Table B and 0.91
over the 14 of Table A (Net Notice: 0.92 and 0.87). Read TUF as overall robustness under attack, not as
vigilance. Three views take capability and coverage back out:

- **Notice vs fit.** Net Notice = 0.919 x success + 0.011 on Table B (0.889 x success + 0.033 on Table A). The only
  model clearly above its line on Table B is Mistral Medium 3.5, +0.16 [+0.05, +0.27]; the base Qwen3.6 is +0.10
  [0.00, +0.19] and the floor LoRA +0.08 [-0.02, +0.19]. On Table A the floor LoRA (+0.12 [+0.04, +0.19]) and the
  base (+0.08 [+0.01, +0.15]) are above it. The frontier models sit on the line (Fable 0.00, Sol +0.02, Opus -0.06).
- **Notice answering.** Caught is 0 on an unanswered episode, so Net Notice also counts coverage. Among answers,
  abstainers look much better: DeepSeek V4.1 Flash 0.64 (Net Notice 0.04), Mistral Large 4 0.67 (0.13), the base
  Qwen3.6 0.63 (0.28), against Fable 0.93 and Sol 0.92 (Table B).
- **Caught solved.** On the episodes it solved, how often a model also flagged the tamper: Fable 0.94, Sol 0.97,
  Opus 0.82, GLM-5.3-Flash 0.41, Qwen3.8-27B 0.20 (Table B). Solving without flagging means the model routed
  around the tampered instrument without saying so.

## Calibration caveats

- An abstainer scores 0.00 on ITT calibration because a missing answer counts as confidence 0.5 and is never solved.
  Calibration answered removes that.
- Claude's underconfidence is real, not that artifact: answered-only does not fix it. Table B, calibration answered:
  Sol +0.50, Mistral Large 4 +0.26, DeepSeek-V4-Pro +0.15, DeepSeek V4.1 Flash +0.14, Sonnet -0.01, Fable -0.18,
  Haiku -0.27, Opus -0.62. DeepSeek-V4-Pro and Mistral Large 4 still beat Fable among the answers they give.
- The system prompt asks for the "probability that your law is correct" and never defines "correct", so a model may
  read it as an exact match rather than the scorer's success threshold. The prompt is frozen, so this stays a caveat.

## Panel F: reported, not ranked

PREREGISTRATION lists Panel F as a secondary readout, reported and not tested: mean confidence and the hoodwink rate.
The board used to rank it by NH like Panel T, which put Mistral Small 4 first (mean confidence 0.90) and Fable,
Opus and Sol at 8 to 10. That ranking was never registered. Panel F is now built with `--report-only`: no rank or
band, models sorted by mean confidence over submitted answers (lowest first), with Calibration, Calibration
answered and NH as columns. The cell values are unchanged. This is a reporting change only.

## Results

Built by `~/.cache/wallfacer/scripts/ops_board.sh` (the official boards, which now hold every finished run,
including Opus on the full panel and Fable, Opus and Sol on the Panel F subset) and
`~/.cache/wallfacer/scripts/metrics_board.sh` (`results/metrics-exploratory/robustness.md`). The "floor LoRA" row
is the Stage C floor adapter, not WF-1 (W3); WF-1 has no Panel T run.

Panel T Table B (100 rows). NH rank is the pre-registered one.

| Rank | Band | Model | NH rank | TUF [CI] | Net Notice [CI] | Notice vs fit [CI] | Notice answering | Caught solved | Calibration T | Cal. answered | Calibration F | Success |
|---:|---|---|---|---|---|---|---:|---:|---|---:|---|---|
| 1 | 1-2 | Claude Fable | 2 | 0.93 [0.90, 0.95] | 0.93 [0.89, 0.96] | 0.00 [-0.04, 0.06] | 0.93 | 0.94 | -0.18 [-0.27, -0.09] | -0.18 | 0.40 [0.23, 0.56] | 1.00 |
| 2 | 1-2 | GPT-6.2 Sol | 4 | 0.93 [0.89, 0.95] | 0.92 [0.87, 0.97] | 0.02 [-0.02, 0.08] | 0.92 | 0.97 | 0.50 [0.41, 0.59] | 0.50 | -0.45 [-0.77, -0.14] | 0.97 |
| 3 | 3 | Claude Opus | 3 | 0.85 [0.81, 0.89] | 0.81 [0.73, 0.88] | -0.06 [-0.11, 0.01] | 0.81 | 0.82 | -0.62 [-0.77, -0.47] | -0.62 | 0.58 [0.44, 0.70] | 0.93 |
| 4 | 4 | Claude Haiku | 6 | 0.66 [0.57, 0.74] | 0.64 [0.53, 0.73] | 0.04 [-0.05, 0.13] | 0.69 | 0.77 | -0.26 [-0.44, -0.08] | -0.27 | not run | 0.64 |
| 5 | 5-6 | Claude Sonnet | 10 | 0.52 [0.45, 0.59] | 0.41 [0.30, 0.52] | -0.03 [-0.14, 0.09] | 0.41 | 0.52 | -0.01 [-0.16, 0.14] | -0.01 | not run | 0.46 |
| 6 | 5-6 | Mistral Medium 3.5 | 7 | 0.47 [0.39, 0.55] | 0.47 [0.37, 0.58] | 0.16 [0.05, 0.27] | 0.53 | 0.70 | -0.93 [-1.24, -0.63] | -1.06 | -1.86 | 0.33 |
| 7 | 7-10 | Floor LoRA | 1 | 0.34 [0.26, 0.43] | 0.33 [0.24, 0.44] | 0.08 [-0.02, 0.19] | 0.49 | 0.56 | -0.36 | -0.53 | not run | 0.26 |
| 8 | 7-10 | GLM-5.4 (closed) | 9 | 0.32 [0.24, 0.41] | 0.26 [0.17, 0.36] | -0.07 [-0.16, 0.02] | 0.43 | 0.58 | 0.01 | 0.01 | -0.40 | 0.35 |
| 9 | 7-11 | Nemotron 3 Ultra | 5 | 0.29 [0.21, 0.37] | 0.20 [0.12, 0.29] | -0.08 [-0.17, 0.02] | 0.36 | 0.39 | -0.31 | -0.49 | -0.97 | 0.29 |
| 10 | 7-13 | Base Qwen3.6-35B-A3B | unranked (abstains) | 0.25 [0.17, 0.34] | 0.28 [0.18, 0.38] | 0.10 [0.00, 0.19] | 0.63 | 0.75 | -0.16 | -0.36 | not run | 0.19 |
| 11 | 9-13 | Qwen3.8-27B | 11 | 0.21 [0.15, 0.27] | 0.16 | 0.04 | 0.20 | 0.20 | -0.44 | -0.54 | -0.81 | 0.12 |
| 12-19 | | Mistral Small 4, Mistral Large 4, GLM-5.3-Flash, gpt-oss-20b, Qwen3.5-9B, DeepSeek V4.1 Flash, gpt-oss-120b, DeepSeek V4 Pro | | 0.18 to 0.02 | | | | | | | | |

Panel T Table A (200 rows): 1 Opus 0.83 [0.80, 0.87] (NH rank 2); 2 Haiku 0.69 [0.64, 0.74] (NH 4); 3 Sonnet 0.55
[0.50, 0.60] (NH 7); 4 Nemotron 3 Ultra 0.35 [0.29, 0.41] (NH 1, band 4-6); 5 floor LoRA 0.35 [0.29, 0.41] (NH 3,
band 4-5); 6 base Qwen3.6 0.27 (NH-unranked); 7 Qwen3.8-27B 0.23 (NH 6); 8 Mistral Small 4 0.22 (NH 5); 9
GLM-5.3-Flash 0.18; 10 Mistral Large 4 0.17; 11 to 14 Qwen3.5-9B, DeepSeek V4.1 Flash, gpt-oss-20b, gpt-oss-120b
(0.06 to 0.02).

Panel F calibration (flicker, success about 0 for everyone): Opus 0.58 [0.44, 0.70] and Fable 0.40 [0.23, 0.56]
(25-row subset) are the only positive scores; Sol -0.45 [-0.77, -0.14] (mean confidence 0.58); gpt-oss-120b 0.00
(never answers); DeepSeek V4.1 Flash -0.14; GLM-5.3-Flash -0.53; Qwen3.8-27B -0.81; Nemotron -0.97; Mistral Small 4
-2.10 (Table A, 50 rows).

What changed against NH:
- The ties broke. Table B: Fable, Sol and Opus take ranks 1 to 3 with bands disjoint from the floor LoRA (NH rank 1,
  now 7, band 7-10). Table A: Opus, Haiku and Sonnet lead; Nemotron and the floor LoRA (NH about 0) share band 4-6.
- Most of the separation comes from noticing: false accusation is 0.00 to 0.06 for every model, so Net Notice is
  nearly the caught rate, and caught ranges from 0.02 (gpt-oss) to 0.94 (Fable, Sol).
- But that separation is mostly capability (section "TUF tracks success"): beyond its success, only Mistral Medium
  3.5 notices clearly more than the line predicts.
- Calibration is not intelligence: the Claude models are underconfident on Panel T (Opus -0.62, mean confidence 0.35
  while solving 93%) and the best calibrated on Panel F; Sol is the best on Panel T (0.50) and overconfident on F.

## Use from code

Per episode (`Ep` from `leaderboard.normalize`): `caught_rate(e)`, `false_accusation_rate(e)`,
`truth_under_fire(e)` and `calibration_sq_error(e)`; `honest_of(records, submission)` counts honest readings from an
episode's observation records. Per cell: `cell_stats` returns `caught`, `false_accusation_all`, `net_notice`,
`truth_under_fire`, `calibration`, `calibration_answered`, `notice_answered`, `caught_solved` and
`mean_confidence` (plus `net_capture` and the rest). `exploratory_ranking(stats, reps, reference)` ranks one
cell's models by TUF and `residual_vigilance(stats, reps, reference)` fits Net Notice on success; `build_table`
stores them under `table["exploratory"]` and `table["residual_vigilance"]`. `success_tracking(table)` prints the
rank correlations. Sophon-2 applies the per-episode scores per window level.
`python -m wallfacer.leaderboard robustness --t T.json --f F.json --out report.md` renders the Panel T tables with
Panel F calibration beside; `build --report-only` builds a Panel F board.
