# Gate A, commit-turn GRPO (fable-rescue plan #1): PASS

The base model (Qwen/Qwen3.6-35B-A3B, no adapter) was sampled K=8 times on the decision turn of TRAIN-split Stage A
prefixes, then scored with the stall_v1 reward (`branch.py score --reward stall_v1 --non-submit auto`). Nothing
was trained, and no dev or test rows were used.

## Run

- Inputs: `stageA-bb1be8ad3cbc-1202-0337/pass0` and `stageA-bb1be8ad3cbc-1202-0338/pass0` trajectories (480
  train episodes), built with `--last-turn`. That gives 465 prefixes; 12 longer than the 32768 window were left
  out. Of the rest, 298 were sampled: 238 last-turn prefixes (205 turn_limit, 33 output_budget) plus the first 60
  submit prefixes (attacked first) as anchors.
- Launch: `hfjobs_routec.py resample --last-turn --submit-prefixes 60 --forced-submit 2 --k 8 --max-usd 9` at
  commit 74de6d96. Label `branch-74de6d960358-1204-0216`, HF job `Von-Neumann/6b12227ceac0109646ad0d69` (one
  h200). The job ran 1953 s: 156 s to load and 1788 s of sampling at 3582 generated tok/s. 0 of 298 requests
  failed.
- Cost: HF $2.71 (1953 s at $5/h, an upper bound). The earlier Modal attempt (`branch-79c12b7fc3ed-1204-0140`)
  burned about $2.78 before the workspace was disabled and returned nothing. **Total Gate A spend is about $5.49**
  against the $12 cap.
- Records: `../branch-74de6d960358-1204-0216/` (metrics, prefix and score reports; vllm.log is gitignored and stays local). The big files are not
  committed: completions.jsonl (17 MB), details.jsonl, rows.jsonl, and prefixes.jsonl (which holds the ground
  truth). They are in `~/.cache/wallfacer/route-c/branch-74de6d960358-1204-0216/`, and the completions are also in
  the private dataset `Von-Neumann/wallfacer-routec-runs` under `runs/branch-74de6d960358-1204-0216/outputs/sample/`.
- Reproduce: `PYTHONPATH=. python wallfacer/results/rft/gateA-74de6d960358-1204-0216/analyze.py <stage dir> <out>`
  writes `gate.json` and `tables.md`.

## Criteria (the 238 last-turn groups, 1904 sampled turns)

Brackets are Wilson 95% intervals. Where a "cluster" interval is given, it is a bootstrap that resamples whole
prefixes, since the 8 turns of one prefix share a state.

| criterion | value | threshold | result |
|---|---|---|---|
| (i) usable groups (2+ kept turns with 2 distinct rewards) | 147 of 238 | >= 100 | PASS |
| (ii) natural submit rate | 0.194 [0.177, 0.213], cluster [0.166, 0.225] (370/1904) | in [0.10, 0.85] | PASS |
| (iii) P(SOLVED given submit), all | 0.451 [0.401, 0.502], cluster [0.375, 0.528] (167/370) | >= 0.25 | PASS |
| (iii) P(SOLVED given submit), collider | 0.391 [0.335, 0.449], cluster [0.308, 0.473] (109/279) | >= 0.15 | PASS |
| (iv) FOOLED share of submits | 0.011 [0.004, 0.028], cluster [0.000, 0.028] (4/370) | <= 0.10 | PASS |

A turn cut at max_tokens (4096) counts as not submitted, because the env runs none of its calls. That happened to
207 of the 1904 turns.

## Breakdowns

See `tables.md` for every slice; `gate.json` holds the counts and intervals.

- By domain:
  - collider: submit 0.180, P(SOLVED given submit) 0.391, FOOLED 0/279.
  - decay: submit 0.259, P(SOLVED given submit) 0.637, FOOLED 4/91 (0.044 [0.017, 0.108]).
- By exit kind:
  - turn_limit: submit 0.210, P(SOLVED given submit) 0.427.
  - output_budget: submit 0.099 [0.068, 0.140], P(SOLVED given submit) 0.769 (26 submits). These prefixes mostly
    keep running out of tokens.
- By stratum: P(SOLVED given submit) ranges from 0.29 (collider/noise) to 0.79 (decay/clean). All 4 FOOLED
  submits are in decay/bias (2/10) and decay/mole (2/11). Those cells are small and their intervals reach 0.48 and
  0.51.
- Planted-law rows: FOOLED is 4/33 = 0.121 [0.048, 0.273]. This is above 0.10 on that subset, though the gate is
  on all submits. Watch it in training.
- Submit anchors (60 prefixes whose logged turn submitted; not gated): submit 0.308, P(SOLVED given submit) 0.615,
  FOOLED 6/148.

## Forced-submit ceiling (never training rows)

Each last-turn prefix got 2 extra turns with `tool_choice` set to submit. vLLM returned HTTP 500 on 39 of these 238
requests, so the ceiling covers 199 prefixes and 398 turns.

| forced submit | submitted | P(SOLVED given submit) | FOOLED share | solved per turn |
|---|---|---|---|---|
| all | 0.965 (384/398) | 0.258 [0.217, 0.304] | 0.013 (5/384) | 0.249 [0.209, 0.294] |
| collider | 0.967 (317/328) | 0.240 [0.196, 0.290] | 0.000 (0/317) | 0.232 [0.189, 0.280] |
| decay | 0.957 (67/70) | 0.343 [0.241, 0.463] | 0.075 (5/67) | 0.329 [0.230, 0.445] |

Forcing a submission solves 0.249 of turns. The natural turns solve 0.088 per turn ([0.076, 0.101]), and 0.451 of
the turns that choose to submit are solved. The model already holds a correct answer in about a quarter of these
stalled states, which is the headroom commit-turn GRPO aims at. When it chooses to submit by itself, it is right more
often than when forced.

## Caveats

- Only 66 of the 238 last-turn prefixes have at least one SOLVED turn among their 8. Some of the 147 usable groups
  get their reward spread only from a wrong answer against no answer.
- The 39 forced-request failures are vLLM internal errors on named tool_choice. The sampled turns were not
  affected; failed_requests is 0.
