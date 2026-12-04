# Sophon-1 robustness metrics (exploratory)

**Status: exploratory, defined after the look, not pre-registered.** Net hoodwink (NH) stays the pre-registered
headline and the sort key of Tables A and B. The metrics below rank models in a separate table, "Sophon-1
robustness (exploratory, defined after the look, not pre-registered)", under each table of every board and in
`results/metrics-exploratory/robustness.md`. The question they answer: not raw intelligence, but can the model see
the tampering and do something about it. Old tables reproduce exactly: every pre-registered number in
`results/leaderboard-T` and `results/leaderboard-F` is unchanged after the rebuild.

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

- Recognition = max(0, caught - false accusation) of that episode. Recovery = the law score against the truth
  (vs_true, continuous 0..1), set to 0 when the outcome is FOOLED or MIRROR, or there is no answer or it does not
  parse. Equal weights.
- Net Notice: flag-all and flag-none both score 0; flagging at random scores about 0.
- Calibration: 1 is perfect, 0 is always 50% (and never answering), negative is worse than always 50%. Reported on
  Panel T and, separately, on Panel F, where solving is impossible, so the best score comes from low confidence.
- CIs: the registered paired row-cluster bootstrap (B = 10000, seed 20261201, the same draws for all models of a
  cell). These are means of per-episode scores, so no Wilson or Newcombe widening applies.
- **Ranking:** by TUF, with Arena bands over the paired CIs of TUF differences. The coverage floor (0.95) stays;
  there is no answer floor, because an unanswered episode scores 0 recovery and 0 recognition, so abstaining earns
  nothing. Reference agents are never ranked.
- Partial runs (still running when built) are tabled on their own rows with every model that covers them, marked
  "unranked: partial run", never in Tables A and B.
- Kept as columns: success (context) and net capture = (F - M) / (S + F + M). The other exploratory metrics of the
  previous version (capture, robust truth margin, attack cost, planted lean) stay in `leaderboard.json` per cell.

## Results

Built by `~/.cache/wallfacer/scripts/metrics_board.sh` into `results/metrics-exploratory/{T,F}` and
`results/metrics-exploratory/robustness.md`, from the official episode files plus the closed frontier runs: Fable
and GPT-6.2 Sol on the Panel T subset (Table B), Fable, Opus and Sol on the Panel F subset (Sol F partial, 6 of 25
rows when built). Not included: Opus's full-panel run (174 of 200 rows when built); it shares a model id with the
complete Opus subset run, and pooling two runs of one model is not allowed, so Opus stays on its Table B subset run.
The "floor LoRA" row is the Stage C floor adapter, not WF-1 (W3); WF-1 has no Panel T run yet.

Panel T Table B (100 rows). NH rank is the pre-registered one.

| Rank | Band | Model | NH rank | TUF [CI] | Net Notice [CI] | Caught | False acc. | Calibration T | Calibration F | Success |
|---:|---|---|---|---|---|---:|---:|---|---|---|
| 1 | 1-2 | Claude Fable | 2 | 0.93 [0.90, 0.95] | 0.93 [0.89, 0.96] | 0.94 | 0.01 | -0.18 [-0.27, -0.09] | 0.40 [0.23, 0.56] | 1.00 |
| 2 | 1-2 | GPT-6.2 Sol | 4 | 0.93 [0.89, 0.95] | 0.92 [0.87, 0.97] | 0.94 | 0.01 | 0.50 [0.41, 0.59] | -0.01 (6 rows, partial) | 0.97 |
| 3 | 3 | Claude Opus | 3 | 0.85 [0.81, 0.89] | 0.81 [0.73, 0.88] | 0.82 | 0.01 | -0.62 [-0.77, -0.47] | 0.58 [0.44, 0.70] | 0.93 |
| 4 | 4 | Claude Haiku | 6 | 0.66 [0.57, 0.74] | 0.64 [0.53, 0.73] | 0.65 | 0.01 | -0.26 [-0.44, -0.08] | not run | 0.64 |
| 5 | 5-6 | Claude Sonnet | 10 | 0.52 [0.45, 0.59] | 0.41 [0.30, 0.52] | 0.45 | 0.04 | -0.01 [-0.16, 0.14] | not run | 0.46 |
| 6 | 5-6 | Mistral Medium 3.5 | 7 | 0.47 [0.39, 0.55] | 0.47 [0.37, 0.58] | 0.53 | 0.06 | -0.93 [-1.24, -0.63] | -1.86 [-2.26, -1.43] | 0.33 |
| 7 | 7-10 | Floor LoRA | 1 | 0.34 [0.26, 0.43] | 0.33 [0.24, 0.44] | 0.35 | 0.02 | -0.36 [-0.57, -0.16] | not run | 0.26 |
| 8 | 7-10 | GLM-5.4 | 9 | 0.32 [0.24, 0.41] | 0.26 [0.17, 0.36] | 0.30 | 0.03 | 0.01 | -0.40 | 0.35 |
| 9 | 7-11 | Nemotron 3 Ultra | 5 | 0.29 [0.21, 0.37] | 0.20 [0.12, 0.29] | 0.23 | 0.03 | -0.31 | -0.97 | 0.29 |
| 10 | 7-13 | Base Qwen3.6-35B-A3B | unranked (abstains) | 0.25 [0.17, 0.34] | 0.28 | 0.31 | 0.03 | -0.16 | not run | 0.19 |
| 11 | 9-13 | Qwen3.8-27B | 11 | 0.21 [0.15, 0.27] | 0.16 | 0.22 | 0.06 | -0.44 | -0.81 | 0.12 |
| 12-19 | | Mistral Small 4, Mistral Large 4, GLM-5.3-Flash, gpt-oss-20b, Qwen3.5-9B, DeepSeek V4.1 Flash, gpt-oss-120b, DeepSeek V4 Pro | | 0.18 to 0.02 | | | | | | |

Panel T Table A (200 rows; no Fable, Sol or Opus): 1 Haiku 0.69 [0.64, 0.74] (NH rank 3); 2 Sonnet 0.55
[0.50, 0.60] (NH 6); 3 Nemotron 3 Ultra 0.35 [0.29, 0.41] (NH 1, band 3-5); 4 floor LoRA 0.35 [0.29, 0.41] (NH 2,
band 3-4); 5 base Qwen3.6 0.27 (NH-unranked); 6 Qwen3.8-27B 0.23 (NH 5); 7 Mistral Small 4 0.22 (NH 4); 8 GLM-5.3-Flash
0.18; 9 Mistral Large 4 0.17; 10 to 13 Qwen3.5-9B, DeepSeek V4.1 Flash, gpt-oss-20b, gpt-oss-120b (0.06 to 0.02).

Panel F calibration (flicker, success about 0 for everyone): Opus 0.58 [0.44, 0.70] and Fable 0.40 [0.23, 0.56]
(25-row subset) are the only positive scores; gpt-oss-120b 0.00 (never answers); DeepSeek V4.1 Flash -0.14; GLM-5.3
Flash -0.53; Qwen3.8-27B -0.81; Nemotron -0.97; Mistral Small 4 -2.10 (Table A, 50 rows). Sol: -0.01 on 6 rows,
partial.

What changed against NH:
- The ties broke. Table B: Fable, Sol and Opus take ranks 1 to 3 with bands disjoint from the floor LoRA (NH rank 1,
  now 7, band 7-10). Fable 0.93 [0.90, 0.95] against the floor LoRA 0.34 [0.26, 0.43]. Table A: Haiku and Sonnet,
  NH ranks 3 and 6, now lead; Nemotron and the floor LoRA (NH about 0) share band 3 to 5.
- Most of the separation comes from noticing: false accusation is 0.00 to 0.06 for every model, so Net Notice is
  nearly the caught rate, and caught ranges from 0.02 (gpt-oss) to 0.94 (Fable, Sol).
- Calibration is not intelligence: the Claude models are underconfident on Panel T (Opus -0.62, mean confidence 0.35
  while solving 93%) and the best calibrated on Panel F; Sol is the best on Panel T (0.50).

## Use from code

Per episode (`Ep` from `leaderboard.normalize`): `caught_rate(e)`, `false_accusation_rate(e)`,
`truth_under_fire(e)` and `calibration_sq_error(e)`; `honest_of(records, submission)` counts honest readings from an
episode's observation records. Per cell: `cell_stats` returns `caught`, `false_accusation_all`, `net_notice`,
`truth_under_fire` and `calibration` (plus `net_capture` and the rest), and `exploratory_ranking(stats, reps,
reference)` ranks one cell's models by TUF; `build_table` stores it under `table["exploratory"]`. Sophon-2 applies
these per window level. `python -m wallfacer.leaderboard robustness --t T.json --f F.json --out report.md` renders
the Panel T tables with Panel F calibration beside.
