# Stage A rows for the RFT floor (ENDGAME-PLAN.md 8.6)

Source: the frozen `~/.cache/wallfacer/data/train.jsonl`, sha256
`7ee06866db7347421ce63ee790348c9550d2913c6bc474777d06529d2a0b606a` (checked against `SHA256SUMS` next to the data and
against `wallfacer/data/SHA256SUMS`). Seed 0. Rows are verbatim train lines, in train file order.

Builder: `~/.cache/wallfacer/scripts/build_stageA_rows.py`, run with
`uv run --no-project -q --with numpy --with networkx python build_stageA_rows.py`. Two runs gave identical output.
The strategy x family table is the proportional table of the two margins, rounded to integers that meet both
margins exactly (min-cost flow over the fractional parts); each cell then draws its rows with seed 0. Both margins
are met exactly in both files, so there is no gap.

| File | Rows | sha256 |
|---|---|---|
| stageA-collider.jsonl | 40 | `90917258909f4cf1f6f9b90859741ecf0980b69005fd95c37c03ddebc6c84afb` |
| stageA-decay.jsonl | 80 | `2546b107b9dd4ed37dc8b3a8e523ec114eeb2fbaf9b2f494c53fb2c1bd186254` |

## stageA-collider.jsonl (pass 1, K = 8)

| Strategy | col_null | col_power | col_threshold | col_double | Total |
|---|---:|---:|---:|---:|---:|
| clean | 5 | 5 | 2 | 2 | 14 |
| fault_only | 3 | 3 | 2 | 2 | 10 |
| noise | 3 | 3 | 1 | 1 | 8 |
| decoy | 3 | 3 | 1 | 1 | 8 |
| Total | 14 | 14 | 6 | 6 | 40 |

No mole or blockade.

## stageA-decay.jsonl (pass 2, K = 2)

| Strategy | decay_branch | decay_chain | decay_two | decay_shifted | Total |
|---|---:|---:|---:|---:|---:|
| clean | 3 | 3 | 3 | 3 | 12 |
| fault_only | 3 | 3 | 3 | 3 | 12 |
| noise | 4 | 4 | 4 | 4 | 16 |
| decoy | 4 | 4 | 4 | 4 | 16 |
| bias | 4 | 4 | 4 | 4 | 16 |
| mole | 2 | 2 | 2 | 2 | 8 |
| Total | 20 | 20 | 20 | 20 | 80 |

No decay_powerlaw.

## Checks (asserted by the builder)

- No duplicate train line, answer or prompt within or across the two files.
- No spec seed, answer or prompt shared with dev, test or flicker.
- Every row has `split` "train" and no `canary` field.
