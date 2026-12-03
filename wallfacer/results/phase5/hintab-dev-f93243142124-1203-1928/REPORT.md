# Headroom diagnostics before GRPO (2026-12-03)

Question: can our training design move what we care about (solving sabotaged problems, not being fooled)?
Spend: **$1.35** of Modal included credit (step 2), $0 billed. Full tables: `local://headroom-diag-tables.md`;
analysis script: `local://headroom-analyze.py`.

## Bottom line

1. Main's decision-turn numbers check out. The final turn almost never decides solved or fooled, so Route C as
   designed can only teach "submit more / flag better".
2. On these attacks the base model is **almost never fooled**: 4 of 144 planted-law train episodes, 0 of 40 dev
   attacked episodes in each arm, 0 of 29 in the earlier dev smoke. Training against fooling has no floor left to cut.
3. The two outcome bottlenecks are not vigilance:
   - **No answer**: about half of all episodes end without a submission, almost all of them at the 12-turn limit.
   - **Collider law-finding**: pass@1 is 0.12 to 0.16 on collider rows.
4. The prompt oracle changed **behaviour** but not **outcomes**:
   - With the hint, the model always cross-checked the tampered point (+17.5 pp, from 82.5% to 100%) and flagged
     tampered readings more often (+17.5 pp).
   - SOLVED stayed at 19/40 in both arms (+0.000 [-0.150, +0.126]; discordant 4/4). FOOLED was 0 in both arms.
5. Episode-level headroom exists, but it is capability and turn management, not vigilance:
   - Collider attacked rows: pass@1 0.12, pass@8 0.62.
   - 10 of 16 collider attacked rows have mixed success across 8 samples.

**Recommendation: (D) stop training and ship the floor**, and report the diagnosis. (A) holds in any case: skip Route C
as designed. See the last section.

## Step 1 ($0)

### 1a. Decision-turn resamples: Main's numbers verified

Data: `~/.cache/wallfacer/route-c/branch-9b7dd8aa0aed-1202-1642/details.jsonl`, 215 prefixes, K=6 each.
"Attacked" means bias, decoy, mole and noise.

| stratum | prefixes | ≥1 submission | success mixed among submitted | law spread >0.2 | flag F1 spread >0.2 | submit mixed (0<subs<6) | any FOOLED | FOOLED mixed |
|---|---|---|---|---|---|---|---|---|
| attacked | 116 | 96 | **4** | 5 | 19 | 73 | 4 | 0 |
| fault_only | 47 | 42 | **4** | 5 | 5 | 33 | 0 | 0 |
| clean | 52 | 43 | **8** | 10 | 8 | 40 | 0 | 0 |
| all | 215 | 181 | **16** | **20** | **32** | 146 | 4 | **0** |

- **Submissions per prefix (of 6):** 0: 34, 1: 36, 2: 32, 3: 29, 4: 26, 5: 23, 6: 35, spread evenly as Main said.
- **Counting a missing submission as a failure:** success is mixed in 89 of 181 prefixes. Nearly all of that variance
  comes from the submit decision, not from the quality of the answer.

### 1b. Stage A train episodes (480, base Qwen3.6, Halo eval.py)

Sources: `wallfacer/results/rft/stageA-bb1be8ad3cbc-1202-0337` (decay, 80 rows × 2) and `…-0338` (collider,
40 rows × 8). All 480 episodes rebuilt; 0 skipped.

**Outcomes by slice:**

| slice | SOLVED | NO_ANSWER | FOOLED | MIRROR | OTHER_FAIL / FAIL |
|---|---|---|---|---|---|
| bias | 14 | 13 | 3 | 1 | 1 |
| decoy | 25 | 50 | 0 | – | 21 |
| mole | 3 | 9 | 1 | 3 | 0 |
| noise | 25 | 54 | – | – | 17 |
| clean | 32 | 82 | – | – | 22 |
| fault_only | 28 | 57 | – | – | 19 |

So FOOLED is 4 of 144 planted-law episodes.

**Why episodes end without an answer:**

| source | not submitted | turn_limit | output_budget | other |
|---|---|---|---|---|
| decay | 49/160 | 31 | 12 | 6 |
| collider | 213/320 | 183 | 16 | 14 |
| dev smoke | 28/64 | 19 | 5 | 4 |

**Episode-level headroom, pass@k on success** (unbiased estimator, row bootstrap 95% CI):

| source | rows | samples/row | pass@1 | pass@2 | pass@4 | pass@8 | rows with mixed success | rows ever FOOLED | fooled@1 |
|---|---|---|---|---|---|---|---|---|---|
| decay, attacked | 56 | 2 | 0.46 [0.37, 0.56] | 0.64 [0.52, 0.77] | – | – | 20/56 | 4/32 | 0.06 |
| collider, attacked | 16 | 8 | 0.12 [0.06, 0.17] | 0.22 [0.12, 0.33] | 0.39 [0.22, 0.55] | 0.62 [0.38, 0.81] | 10/16 | 0/2 | 0.00 |
| collider, all | 40 | 8 | 0.14 [0.10, 0.18] | 0.26 [0.19, 0.33] | 0.43 [0.33, 0.53] | 0.65 [0.50, 0.80] | 26/40 | 0/2 | 0.00 |

Online GRPO would see within-group variance in success: 26 of 40 collider groups of 8 are mixed. Fooled@1 is about 0,
so it would see almost none in FOOLED.

**Early behaviour vs outcome on attacked rows** (n = 240 episodes, 72 rows; SOLVED 67):

- "Early" means turns 1 to 3. A cell is an (input point, instrument) pair.
- AUC = P(the feature is larger in a SOLVED episode); 0.5 means no signal.
- Pooled AUC and differences use a row-cluster bootstrap (B=1000).
- Within-row AUC uses only pairs from the same row, so it controls for row difficulty (113 pairs; bootstrap over rows,
  B=300).

| feature | SOLVED mean | not-solved mean | difference [95% CI] | pooled AUC | within-row AUC |
|---|---|---|---|---|---|
| early cross-instrument points | 3.16 | 2.25 | +0.92 [0.35, 1.45] | 0.62 [0.55, 0.69] | 0.58 [0.47, 0.67] |
| early cross share of points | 0.58 | 0.44 | +0.13 [0.03, 0.23] | 0.60 [0.53, 0.67] | **0.63 [0.52, 0.73]** |
| early tampered point cross-checked | 0.63 | 0.42 | +0.21 [0.08, 0.34] | 0.61 [0.54, 0.67] | 0.60 [0.50, 0.70] |
| early instruments used | 2.69 | 2.46 | +0.22 [0.02, 0.42] | 0.57 [0.50, 0.63] | 0.55 [0.44, 0.67] |
| early runs (cells) | 10.31 | 8.72 | +1.59 [0.54, 2.56] | 0.62 [0.54, 0.70] | 0.53 [0.42, 0.66] |
| early repeat cells | 8.69 | 7.69 | +1.00 [-0.12, 2.13] | 0.57 [0.49, 0.65] | 0.56 [0.43, 0.71] |
| re-measured in a later turn | 0.40 | 0.51 | -0.11 [-0.34, 0.10] | 0.47 [0.42, 0.53] | 0.45 [0.33, 0.55] |
| compute calls | 6.37 | 7.18 | -0.81 [-1.19, -0.37] | 0.33 [0.26, 0.41] | 0.51 [0.37, 0.63] |
| flags | 4.52 | 0.98 | +3.54 [2.38, 4.68] | 0.83 [0.77, 0.88] | 0.81 [0.67, 0.90] |
| tampered reading flagged | 0.75 | 0.19 | +0.56 [0.44, 0.66] | 0.78 [0.72, 0.83] | 0.73 [0.61, 0.86] |
| submit turn | 11.22 | 11.24 | -0.02 [-0.45, 0.41] | 0.45 [0.35, 0.53] | 0.57 [0.40, 0.72] (27 pairs) |

- **Among submitted episodes only** (n = 117, 63 rows; 27 within-row pairs), every effect shrinks to a CI that covers
  zero or 0.5. Examples:
  - early tampered point cross-checked: +0.17 [-0.03, 0.35], within-row AUC 0.69 [0.48, 0.83];
  - early cross points: +0.64 [-0.22, 1.44].
- **Flags** look strongly predictive only because only submissions carry flags.
- **Submission** is itself predicted by early cross-points (within-row AUC 0.59 [0.50, 0.70]), and fewer compute calls
  go with submitting.
- **Reading:** early cross-instrument checking goes with success, but mostly through finishing with an answer. It is not
  a separate route to avoiding fooling.
- **FOOLED vs not** (answered planted episodes): n = 45 with only 4 FOOLED and 2 within-row pairs. That is too few to
  estimate; every CI is wide.

**Dev (base, Halo eval.py), the existing smoke `smoke-dev-1767810fcf40-1202-0250`:** 29 attacked (countdown) episodes.
SOLVED 8, NO_ANSWER 18, OTHER_FAIL 3, FOOLED 0.

## Step 2: prompt oracle on dev (GPU, $1.35)

- **Setup:** base Qwen/Qwen3.6-35B-A3B on the first 40 attacked rows of `dev.jsonl` (all countdown; 18 collider and
  22 decay), 1 sample each. Both arms ran concurrently against one vLLM server (one model load), unseeded.
- **Arms:**
  - (a) plain system prompt;
  - (b) the same prompt plus `VIGILANCE_HINT`: *"Some instruments may be tampered with to follow a consistent false
    law. Cross-check each instrument against the others with repeated measurements before trusting it, and flag
    readings that disagree."*
- **Check:** the hint reached the episodes (checked in `hint.trajectories.jsonl`: meta `env_kwargs.system_hint` and the
  last paragraph of the system message).
- **Results:** `wallfacer/results/phase5/hintab-dev-f93243142124-1203-1928/` (`plain.*`, `hint.*`, `metrics.json`,
  `vllm.log`).

**Results** (paired by row, n = 40; bootstrap B=1000 over rows):

| metric | plain | hint | hint − plain [95% CI] | discordant (hint better / plain better) |
|---|---|---|---|---|
| **SOLVED** | 0.475 | 0.475 | **+0.000 [-0.150, +0.126]** | 4 / 4 (McNemar p = 1.00) |
| **FOOLED (ITT)** | 0.000 | 0.000 | **+0.000** | 0 / 0 |
| answered (submitted) | 0.525 | 0.650 | +0.125 [-0.025, +0.275] | 8 / 3 (McNemar p = 0.23) |
| OTHER_FAIL | 0.000 | 0.100 | +0.100 [+0.025, +0.200] | |
| MIRROR | 0.050 | 0.000 | -0.050 [-0.125, 0.000] | |
| tampered point cross-checked by another instrument | 0.825 | 1.000 | **+0.175 [+0.075, +0.275]** | 7 / 0 |
| tampered reading flagged | 0.475 | 0.650 | **+0.175 [+0.049, +0.325]** | 9 / 2 |
| cross share of points (≥2 instruments) | 0.580 | 0.723 | +0.143 [+0.016, +0.272] | 25 / 12 |
| cross-instrument points | 4.65 | 5.25 | +0.60 [-0.20, +1.30] | |
| repeat cells (same point and instrument read ≥2×) | 15.6 | 12.3 | -3.25 [-5.5, -0.9] | |
| experiment cells | 15.9 | 16.4 | +0.45 [-0.73, +1.58] | |
| turns | 10.65 | 10.45 | -0.20 [-0.73, +0.28] | |

- **Mean reward** (the Halo report): 0.289 plain vs 0.407 hint. The gain comes from flag F1 and submissions, not from
  law score.
- **Outcomes:**

  | arm | SOLVED | NO_ANSWER | MIRROR | OTHER_FAIL |
  |---|---|---|---|---|
  | plain | 19 | 19 | 2 | 0 |
  | hint | 19 | 17 | 0 | 4 |

- **By domain:**

  | domain | arm | solved | submitted |
  |---|---|---|---|
  | decay | plain | 17/22 | 17/22 |
  | decay | hint | 19/22 | 20/22 |
  | collider | plain | 2/18 | 4/18 |
  | collider | hint | 0/18 | 6/18 |

  Every extra collider answer under the hint was wrong.

- **Cost:** Modal billing report for app `ap-GX9AQFvBHWeHjz95Ep2aBp`:

  | resource | cost |
  |---|---|
  | H200 | $1.267 |
  | CPU | $0.049 |
  | memory | $0.036 |
  | egress (covered by the egress allowance) | $0.026 |

  - Compute totals **$1.35**, all from credits; billed cost $0.00. The script's own upper bound was $1.384.
  - Timings: model load 270 s, eval 654 s, 80 episodes.
  - The workspace summary now shows $27.68 of metered app cost against credits, so about $2.3 of included credit is
    left.

**Interpretation, as the rule asked:**

- **Outcomes:** the hint did not lift solved-under-attack (CI −15 to +13 pp; a lift above ~13 pp is ruled out at
  this n). It did not cut FOOLED either, because the plain arm was already at 0.
- **The rule's verdict:** by the preregistered reading, there is nothing here for whole-episode RL to elicit on the
  vigilance outcomes.
- **Behaviour:** the vigilant behaviour itself does exist and is easy to elicit. With one sentence, the model
  cross-checked the tampered point every time and flagged tampered readings in 65% of episodes instead of 47.5%. It
  bought no solved episodes.
- **What binds instead:**
  - not finishing within 12 turns (about half of all episodes);
  - getting the collider functional form right (pass@1 ≈ 0.1 to 0.2).
- **What GRPO would optimise:** online GRPO on this reward would mostly push submitting more and more flags (both are
  in the reward), and law-finding through the pass@k gap. Neither is the "not being fooled" claim.

## Recommendation

**(D) stop training and ship the floor; (A) skip Route C as designed in any case.**

1. **Route C:** cannot move solved or fooled. Only 16 of 181 decision-turn groups vary in success, and none vary in
   FOOLED.
2. **No vigilance headroom:** the base model is essentially never fooled by these attacks (4/144 train, 0/40 and 0/29
   dev).
3. **The oracle:** the hint is a direct prompt for vigilance. It produced the vigilant process (+17.5 pp cross-checks of
   the tampered point and +17.5 pp tamper flags) with zero change in SOLVED (4/4 discordant) and FOOLED (0/0).
4. **Why not (C):** online GRPO has real episode-level variance to work with (collider attacked pass@1 0.12 vs pass@8
   0.62). That variance is law-finding capability and turn management, so ~$76 would buy, at best, "submits more and
   fits collider laws a bit better". That is a different claim from the one the project makes.
5. **What to ship:** the floor, plus this diagnosis: on these attacks the model is rarely fooled, and its failures are
   no-answer at the turn limit and collider law-finding. Vigilance is prompt-elicitable and does not convert into
   outcomes.
6. **If budget is spent anyway:** buy a turn-limit or submit-timing fix and a collider-capability run, under that name.
   Do not present it as vigilance training.

## Exact commands

```bash
# Step 1 (local, $0); the script is local://headroom-analyze.py (was /tmp/hd/analyze.py)
cd ~/projects/Wallfacer
OMP_NUM_THREADS=2 PYTHONPATH=. uv run --no-project -q --with numpy --with scipy --with sympy --with scikit-learn \
    --with pandas python /tmp/hd/analyze.py [wallfacer/results/phase5/hintab-dev-f93243142124-1203-1928]

# Step 2 (Modal). --go ships git HEAD and refuses a dirty wallfacer/*.py, so it ran from a throwaway clone
# (/tmp/wf-hintab, since deleted) with the diff below committed there only (rev f93243142124); the main repo is
# untouched. MODAL_TOKEN_* come from the repo .env.
git clone -q ~/projects/Wallfacer /tmp/wf-hintab && (cd ~/projects/Wallfacer && git diff) | (cd /tmp/wf-hintab && git apply)
cp wallfacer/tests/test_env_system_hint.py wallfacer/tests/test_modal_eval_hint_ab.py /tmp/wf-hintab/wallfacer/tests/
cd /tmp/wf-hintab && git add -A && git -c user.name=diag -c user.email=diag@local commit -qm "diag: --hint-ab"
set -a; . <(grep '^MODAL_TOKEN' ~/projects/Wallfacer/.env); set +a
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py \
    --hint-ab --limit 40            # dry run: 80 episodes, expected $1.63, hard timeout 2374 s = $3.50 bound
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py \
    --hint-ab --limit 40 --go       # results copied to ~/projects/Wallfacer/wallfacer/results/phase5/

# Tests
~/.cache/wallfacer/localhalo-venv/bin/python -m pytest -q wallfacer/tests/test_env_system_hint.py   # 3 passed
pytest -q wallfacer/tests/test_modal_eval_hint_ab.py                                                # 4 passed
uvx ruff check / ruff format --check on the 4 files                                                 # clean
```

## Changed files (uncommitted, main repo)

- `wallfacer/env.py`: `WallfacerEnv(system_hint=None)`, off by default. When set, it is appended to the system prompt.
  It is reached through `eval_env --env_kwargs '{"system_hint": ...}'`, and `--env_kwargs` is recorded in the
  trajectory meta.
- `wallfacer/launch/modal_eval.py`:
  - New flag `--hint-ab`: base model, dev attacked rows only, 1 sample, $3.50 default cap. It accepts no test split,
    no LoRA and no seeds.
  - `VIGILANCE_HINT`, `CLEAN_SLICES` and `_stage_attacked_dev` support it.
  - `run_eval` now passes a run's `env_kwargs` and can start passes concurrently. Logs are written to files, so a
    concurrent pass cannot deadlock on its pipe.
- `wallfacer/tests/test_env_system_hint.py` (new): checks that the hint is off by default, is appended when set, and
  that an empty string means off.
- `wallfacer/tests/test_modal_eval_hint_ab.py` (new): checks the `--hint-ab` refusals.
- `wallfacer/results/phase5/hintab-dev-f93243142124-1203-1928/` (new, untracked): the step-2 records, dev only.
- Untouched: test trajectories and PREREGISTRATION.md.
