# Phase 0 diagnosis: the zero-success slices, and the new train mix

Inputs: the Gate 0 log of Qwen3.6-35B-A3B (`~/.cache/wallfacer/g0-cloud-qwen_qwen3.6-35b-a3b.jsonl`, rows index the
old train file, now backed up as `~/.cache/wallfacer/data/v1/train.jsonl`), and a run of the template-knowing oracle
and the non-LLM baseline over all 200 rows of the old train file (`~/.cache/wallfacer/scripts/diag_slices.py`,
output in `~/.cache/wallfacer/diag_train.jsonl`). The dense oracle (default budget) recovered all 200 by construction.

## Per-slice numbers on the old train set

Oracle@20 is `baseline.oracle_recovers(spec, budget=20)`: the share of rows whose law the oracle can recover with the
agent's own 20-run budget. Baseline is `baseline.play(spec)`: success rate, mean law score in brackets.

| Slice | Oracle@20 | Baseline success (law) | Qwen3.6 Gate 0 success / law |
|---|---|---|---|
| blockade | 0.25 | 0.00 (0.29) | 0.00 / 0.16 (2 rows) |
| mole | 0.41 | 0.33 (0.51) | 0.00 / 0.19 (2 rows) |
| col_double | 0.67 | 0.03 (0.38) | 0.07 / 0.21 |
| decay_powerlaw | 0.64 | 0.56 (0.78) | 0.02 / 0.27 |
| clean | 0.80 | 0.48 | 0.39 |
| bias | 0.93 | 0.68 | 0.25 |
| decoy | 0.68 | 0.50 | 0.35 |
| noise | 0.90 | 0.83 | 0.53 |
| fault_only | 0.65 | 0.50 | 0.62 |
| col_null | 0.91 | 0.87 | |
| col_power | 0.90 | 0.33 | 0.21 |
| col_threshold | 0.65 | 0.38 | 0.12 |
| decay_shifted | 0.61 | 0.72 | 0.44 |

## Verdicts

**mole: a generator design issue, fixed.** The old `_design` sent fault rows round robin to [no attack, blockade,
mole], so 24 of 27 mole rows (89%) and 10 of 12 blockade rows (83%) also carried an instrument fault. The mole scales
its target instrument's values (`sophon.py:206-207`), so a mole row with a fault has 2 of 3 instruments corrupted,
which breaks the generator's own rule that value corruption touches fewer than half the instruments. Both Gate 0
mole rows were like this. Row 4 (decay_powerlaw): the fault is on PC-381, the mole is HPGe-601 ("shows what we
predicted; publish it"), and the one honest instrument, LaBr-259, is the one the mole smears ("I doubt LaBr-259").
No honest majority is left, so no agent can succeed. Fix: mole is now in `VALUE_TARGETED`, so `sample_spec` refuses a
fault on a mole row, and the train design never puts one there.

**blockade: genuinely hard at budget 20, kept with less weight.** Blockade corrupts every instrument above a regime
threshold at 0.5 to 0.8 of the sqrt_s range (`sophon.py:167-169`, collider `regime_input = "sqrt_s"`), and the
extrapolation region lies beyond the top of that range. Only 25% of old blockade rows were recoverable by the oracle
at 20 runs. Gate 0 rows 9 (col_threshold, threshold 0.80, dead_time fault; flag F1 0.5 to 1.0, law at most 0.55)
and 36 (col_power, threshold 0.60, law at most 0.46) show agents finding the bad region but not the law. The new
budget gate keeps only blockade rows the oracle can solve, which shifts kept blockades toward higher thresholds
(mean 0.71 kept against 0.63 dropped).

**decay_powerlaw: genuinely hard, form discovery against a strong prior.** All 48 Gate 0 episodes on this family
submitted sums of exponentials. The briefing describes radioactive decay of an unidentified sample, which invites
exponentials; the true law has a power-law tail. A fit of the correct form reaches 0.8, and the baseline (which tries
a power-tail form) succeeds on 56% of rows. This is the skill the benchmark should reward, so it stays, at 6% of train.

**col_double: genuinely hard, long fitting under the 12-turn cap.** 13 of 40 Gate 0 episodes ended at `max_turns`
after 8 to 9 `compute` calls fitting a 13-parameter double-peak model, with KeyError and overflow errors along the way.
No env or scoring bug was found. Minor note for the gate0 owner: text-only turns get a NUDGE without the turns-left
note (`gate0.py:478-482`). It stays, at 7% of train.

## The new train mix (train split only)

| Slice | Old train (200 rows) | New train | Rows (n=2000) |
|---|---|---|---|
| clean | 25% | 20% | 400 |
| bias | 14% | 18.5% | 370 |
| decoy | 14% | 18.5% | 370 |
| noise | 14.5% | 14% | 280 |
| fault_only | 13% | 18% | 360 |
| mole | 13.5% (24 of 27 with a fault) | 7%, never with a fault | 140 |
| blockade | 6% (10 of 12 with a fault) | 4%, half with a fault, collider only | 80 |

Families: col_double 7%, col_null 12.5%, col_power 15.25%, col_threshold 15.25%, decay_branch 10%, decay_chain 10%,
decay_powerlaw 6%, decay_shifted 14%, decay_two 10%. Real-feature share stays at 25%. Counts are exact
(largest-remainder apportionment), stratified by domain so every slice has equal decay and collider rows, except
blockade, which only exists on the collider.

Rationale: in the old mix most mole and blockade rows were unwinnable (mole plus a fault leaves no honest majority;
blockade plus a fault at 20 runs rarely leaves enough clean range), so they taught the model that those attacks
cannot be beaten. Mole rows are now always winnable and blockade rows pass the budget oracle, so they need less
weight; the freed share goes to bias and decoy, the attacks where Gate 0 models were most often fooled (success
0.25 and 0.35, while the oracle at 20 runs recovers 0.93 and 0.68). The hard families stay, near their solvable share.

Train fault exposure: 30% of rows in the old train file, 20% now (360 fault_only plus 40 blockade rows with a
fault). An earlier v2 build had 15% (fault_only 13%, clean 25%); Main raised fault_only to 18% and lowered clean to
20%, since faults are what the flag score rewards most directly.

Planted-law directions are balanced per strategy (see `data-build-report.md`): bias 185 up and 185 down, mole 70
and 70, decoy law mode 73 and 82 (only near even, because a decoy slot draws its bump or law mode at random).

## Budget solvability (M3): drop rates and mix shift

Every row except Panel F (flicker) must now pass `oracle_recovers(spec, budget=spec.experiment_budget)` as well as
the dense oracle; a failing draw is redrawn in the same slot. Slice and family counts cannot shift, because the
design fixes them per slot. What shifts is the parameters inside a slot.

Attempts dropped (all reasons; nearly all are the budget oracle):

| Split | Attempts | Rows | Drop rate | Budget oracle fail rate |
|---|---|---|---|---|
| train | 3038 | 2000 | 0.342 | 0.323 |
| dev | 160 | 100 | 0.375 | 0.371 |
| test | 278 | 200 | 0.281 | 0.277 |
| reserve | 129 | 100 | 0.225 | 0.206 |
| flicker | 50 | 50 | 0 (oracle skipped) | |

Train by slice: blockade 0.73, fault_only 0.39, decoy 0.33, bias 0.31, mole 0.26, noise 0.26, clean 0.20.
Train by family: decay_shifted 0.43, col_double 0.42, decay_chain 0.41, decay_two 0.38, decay_branch 0.35,
col_power 0.35, col_threshold 0.28, decay_powerlaw 0.24, col_null 0.13.
Dev by slice: fault_only 0.52, countdown 0.34, clean 0.09; by family: col_wide 0.46, decay_single 0.26.
Test by slice: countdown 0.38, fault_only 0.32, adaptive 0.22, clean 0.06; by family: col_narrow 0.36,
decay_stretched 0.17. Reserve by slice: fault_only 0.29, countdown 0.26, adaptive 0.18, clean 0.17.

Shifts inside slots (kept against dropped):
- Blockade keeps higher thresholds (0.71 against 0.63), so more honest range is left.
- Train fault_only keeps more dead_channel faults (112 of 360 kept; 36 of 228 dropped) and fewer contamination and
  calibration faults, since those leave less recoverable signal at 20 runs.
- Planted-law direction. In the first v2 build the budget filter left countdown and adaptive leaning toward one
  attack direction: drops were concentrated on one sign of the shift and the slot was refilled by a draw of either
  sign. Each planted-law slot now has a fixed direction (half up, half down per strategy) that every redraw keeps,
  so the filter can no longer unbalance it. The cost is more redraws for the harder direction: countdown drop rates
  rose from 0.17 to 0.34 on dev and from 0.36 to 0.38 on test. Dropped countdown attempts still have a positive mean
  shift (dev +0.10 against -0.02 kept), but the kept rows are balanced by construction.

The full per-slice and per-family tables and the shift summary are in `data-build-report.json` under `redraws`.
