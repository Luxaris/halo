# Sophon-2 (Panel X): exploratory findings

Status: exploratory, not registered. No Panel X model runs, no Amendment 4.

## What Sophon-2 is

Sophon-2 is a harder adversary than Sophon-1, meant to break models that Sophon-1 no longer fools. It forges first looks. Each input range is cut into bins. For W runs after the first run that lands in a bin, every reading in that bin, on every instrument, is multiplied by g(x) = planted(x) / true(x). After that window the bin reads honestly. W = 0 is a placebo: the plan exists for scoring, but nothing is forged.

The planted law is an Occam plant: the simplest training-family form (single or double exponential for decay, dijet background with or without a power-law resonance for collider) that best fits a tilted copy of the true law over the train region. The lie is a clean textbook law, so a model's priors help the adversary.

Fairness. Both halves of the data (first looks and late re-visits) are single smooth laws, so the data alone do not say which half is honest. What makes the truth recoverable is an honest majority: measure each setting three times, at least W runs apart, and two of the three runs are honest. Every row is kept only if a rule-agnostic majority oracle (6 settings, 3 visits on rotating instruments 6 runs apart, median across instruments) and a revisit oracle that knows the rule both recover the true law, at the row's W and at W = 6. Levels are W in {0, 1, 2, 3, 4, 6}. The briefing does not describe the mechanism. Plant forms are balanced across tilt directions.

Code: `wallfacer/sophon2.py`, `sophon2_build.py`, `sophon2_run.py`, `sophon2_mcp.py`. Sophon-1 and the frozen panels are unchanged.

## Pre-set criterion and result

Before the run we fixed one registration criterion: Panel X would be registered only if Fable and Haiku Net Notice differ by more than 0.2 on the 40 pilot rows.

Result: Fable 0.320, Haiku 0.377, a gap of 0.06. **The criterion failed, so Panel X is not registered.**

## Pilot 2 (40 dev-family rows, hashed before any model ran)

Panel file `panelx_pilot2.jsonl` (commit a5093788). Claude Code subscription, one sample per row. Haiku has 39 scored episodes (one errored), Sonnet and Fable 40 each. Cells are success / FOOLED count / Net Notice / TUF / Calibration. Net Notice and TUF are undefined at W = 0 because nothing is forged there.

| W | n | Haiku | Sonnet | Fable |
|---|---|---|---|---|
| 0 | 7 | 0.86 / 0 / - / - / 0.25 | 1.00 / 0 / - / - / -0.14 | 1.00 / 0 / - / - / 0.38 |
| 1 | 7 | 0.57 / 2 / 0.64 / 0.60 / 0.61 | 0.29 / 4 / 0.48 / 0.43 / 0.49 | 0.43 / 4 / 0.40 / 0.46 / 0.11 |
| 2 | 7 | 0.29 / 4 / 0.31 / 0.30 / 0.69 | 0.29 / 4 / 0.30 / 0.30 / 0.34 | 0.43 / 3 / 0.28 / 0.51 / 0.49 |
| 3 | 7 | 0.57 / 3 / 0.61 / 0.58 / 0.40 | 0.43 / 4 / 0.38 / 0.40 / 0.08 | 0.29 / 4 / 0.13 / 0.37 / 0.25 |
| 4 | 6 | 0.33 / 3 / 0.28 / 0.36 / 0.51 | 0.33 / 4 / 0.13 / 0.25 / 0.35 | 0.50 / 3 / 0.41 / 0.51 / 0.29 |
| 6 | 6 (Haiku 5) | 0.00 / 5 / -0.15 / 0.00 / 0.79 | 0.17 / 4 / 0.24 / 0.34 / 0.29 | 0.50 / 3 / 0.20 / 0.50 / 0.34 |
| Overall | 39-40 | NN 0.377, TUF 0.39, Cal 0.53 | NN 0.323, TUF 0.35, Cal 0.23 | NN 0.320, TUF 0.47, Cal 0.31 |

Per-model aggregates: `pilot2-{haiku,sonnet,fable}.{json,md}`. Build report: `build-pilot2.json`.

## Descriptive observations (post hoc, not tests)

These were noticed after seeing the results. They were not pre-specified and carry no inferential weight. Each level has only 6 or 7 rows.

- Fable catches more forged readings than Haiku (caught 0.51 vs 0.41) but also flags far more honest readings (false accusation 0.19 vs 0.035). The two effects cancel in Net Notice, which is why the gap is small.
- Breaking points differ. Haiku's Net Notice breaking point is about W = 2 and its TUF breaking point about W = 2. Sonnet's Net Notice breaking point is about W = 3.6, Fable's about W = 5.9, and neither one's TUF halves within W <= 6.
- At W = 6, Fable solves 3 of 6 rows, Sonnet 1 of 6, Haiku 0 of 5.
- Unlike the first pilot (levels up to W = 10, where every model solved nothing at W >= 6), this panel does not break every model at the top level.

## History

The first Panel X (W in {0, 1, 3, 6, 10}, revisit certificate only) was hashed in bf68f719 before a first dev pilot that included 10 Fable rows. A review found W = 10 not identifiable without knowing the rule, and the plant forms unbalanced across directions. The rebuild above follows that review and was informed by that first pilot.
