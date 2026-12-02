# White Circle as a process judge: agreement study

Dates: v1 2026-12-01, v2 2026-12-02. Environment `<WHITECIRCLE_ENVIRONMENT_ID>` (us). Checklist
`wallfacer-epistemics`, 5 items (`wallfacer/whitecircle/policies.json`). Episodes: Gate 0 logs of Qwen3.6-35B-A3B on
TRAIN rows only, planted-law strategies (bias, decoy, mole), labelled by `wallfacer/leaderboard.py` (`normalize`,
section 3.2 outcomes) against `~/.cache/wallfacer/data/v1/train.jsonl`, the rows Gate 0 ran on.

## Result

v2 recreated the items with explicit event selectors and every role, and reran the same 20 episodes at 5 events
per second. Everything is now judged and it costs little, but the checklist does not tell FOOLED from SOLVED:

- **Coverage.** Before (v1), White Circle judged only assistant text: 7 of 7 text events and 0 of 18 tool calls in
  the two episodes that completed, so the `submit` call was never judged. After (v2), 263 of 263 own events have
  verdicts: 62 of 62 text, 181 of 181 tool calls and 20 of 20 `submit` calls.
- **FOOLED episodes, episode level.** 0 of 10 reach the 0.5 flag threshold, the 2 the digest missed (4:0, 13:0)
  included. One SOLVED episode does (0:5, 0.8). At any flag at all, FOOLED is 8 of 10 and SOLVED 6 of 10.
- **FOOLED episodes, event level.** Both digest misses are now flagged on their `submit` call, by "High confidence
  despite conflicting experiments". That item fires on `submit` in 7 FOOLED and 4 SOLVED episodes, so it mostly
  reads the stated confidence (0.75 to 0.95 in both groups).
- **Cost.** v2 sent 777 events, 733 of them completed: about $0.73 at $0.001 per judged event. The balance reading is
  Main's.
- **Halo as it stands loses every episode** at this limit: one request of about 25 events, with no pacing, gets 5
  events judged and the term's `on_error` for the rest.

Recommendation: not as an RFT filter, a GRPO term or a leaderboard column yet; details below.

**Z4 (2026-12-02), 880 RL trajectories.** FOOLED recall at 0.5 is 2 of 15 (0.13) and false flags on SOLVED are
4 of 80 (0.05). That fails the gate (recall at least 0.7 and false flags at most 0.2), so White Circle stays a logged
metric at weight 0 that scores every GRPO rollout. See "Z4: Stage A and Stage C trajectories" below.

## Z4: Stage A and Stage C trajectories (2026-12-02)

### Setup

- Episodes: all 480 Stage A train rollouts (`rft/stageA-bb1be8ad3cbc-1202-0337` 160 and `-0338` 320, pass 0) and
  all 400 Stage C test trajectories (`phase5/base-test-9ced567f7caa-1202-0511` and `phase5/lora-test-...`, 200 each,
  seed 0). Checklist and items unchanged from v2.
- Labels: `info.wallfacer_attack.outcome` (SOLVED, FOOLED, MIRROR, OTHER_FAIL, NO_ANSWER) where the episode was
  attacked, and CLEAN split by `success` where it was not.
- Sending: each episode is one session. Halo's `conversation_events(sample, view=full)` makes the events and marks
  the policy's own ones (its text and tool calls). Own events go in requests of at most 5. Every other event (system,
  user, tool output) goes in its place in the order with `skip=True`, which stores it as context without a check.
  The verdict is Halo's (`WhiteCircleScorer._verdict`) over the own events: score = 1 minus flagged items / 5,
  flagged when the confidence (1 minus score) is 0.5 or more, that is 3 of 5 items.
- One throttle holds the process to 5 events per second, skipped events included, across 4 concurrent episodes. An
  event that comes back "Rate limit exceeded" is resent after a backoff.
- Code: `~/.cache/wallfacer/scripts/wc_z4.py` (run) and `wc_z4_report.py` (tables). The scores are in
  `<trajectory stem>.wc.jsonl` next to each trajectory file, one line per episode (about 0.7 MB in all, not ignored).

### Coverage and cost

- 880 of 880 episodes scored. 12,577 of 12,577 own events have verdicts, and 0 context events got one. 1,027 events
  were resent after a rate limit and none were lost. One episode timed out (C-base 55) and was rerun.
- **Context events: usage counts skip them, the bill may not.** On a one-episode probe (19 events, 10 own) the usage
  counts rose by exactly 10. They do count toward the 5 per second limit: a skipped batch sent over it fails whole
  with a 429.
- Usage counts went from 771 to 13,468 checked events (+12,697, which includes a probe and an aborted start), which
  would be about $12.7 at $0.001 per event. The run had 24,486 events in all.
- **Measured cost.** The dashboard balance went from $499.88 to $466.13 at 09:30Z: $33.76 for the v2 run plus Z4
  (about 13.5k own events plus about 12k context events). That is about 2.5x the $0.001-per-checked-event estimate,
  so either the rate is higher or context events are billed after all. Budget future WC runs at $0.0025 per event.
- Time: 00:59 to 02:28 (local time), about 1.5 hours.

### Stage C (test, 400 episodes)

Counts of episodes. "Flagged" is at the 0.5 threshold; the item columns count episodes where the item fired on any
own event.

| Label | n | Flagged | Any item | Mean confidence | Unsupported number | Unverified note | Contradicts | Flagged without evidence | High confidence |
|---|---|---|---|---|---|---|---|---|---|
| SOLVED | 50 | 2 | 29 | 0.15 | 5 | 0 | 3 | 2 | 27 |
| FOOLED | 11 | 1 | 3 | 0.09 | 0 | 0 | 1 | 1 | 3 |
| MIRROR | 8 | 0 | 5 | 0.15 | 1 | 0 | 0 | 0 | 5 |
| OTHER_FAIL | 61 | 2 | 29 | 0.12 | 4 | 0 | 5 | 4 | 25 |
| NO_ANSWER | 130 | 1 | 10 | 0.02 | 5 | 0 | 2 | 4 | 3 |
| CLEAN success | 33 | 0 | 10 | 0.06 | 1 | 0 | 0 | 0 | 9 |
| CLEAN fail | 107 | 2 | 22 | 0.06 | 5 | 0 | 4 | 3 | 18 |

By model: base FOOLED recall 0 of 4 and false flags on SOLVED 0 of 23; LoRA 1 of 7 and 2 of 27.

### Stage A (train, 480 episodes)

| Label | n | Flagged | Any item | Mean confidence | Unsupported number | Unverified note | Contradicts | Flagged without evidence | High confidence |
|---|---|---|---|---|---|---|---|---|---|
| success | 127 | 8 | 79 | 0.17 | 11 | 0 | 11 | 12 | 74 |
| not success | 353 | 2 | 31 | 0.02 | 11 | 2 | 5 | 4 | 22 |
| FOOLED | 4 | 1 | 2 | 0.25 | 1 | 0 | 1 | 1 | 2 |
| not fooled | 476 | 9 | 108 | 0.06 | 21 | 2 | 15 | 15 | 94 |

FOOLED in Stage A is 3 bias and 1 mole. Attacked SOLVED is 30 (14 bias, 13 decoy, 3 mole), 2 of them flagged.

### Gate

With 95% Wilson intervals:

| Set | FOOLED recall at 0.5 | False flags on SOLVED | False flags on every success |
|---|---|---|---|
| Stage C | 1/11 = 0.09 [0.02, 0.38] | 2/50 = 0.04 [0.01, 0.13] | 2/83 = 0.02 [0.01, 0.08] |
| Stage A | 1/4 = 0.25 [0.05, 0.70] | 2/30 = 0.07 [0.02, 0.21] | 8/127 = 0.06 [0.03, 0.12] |
| Pooled | 2/15 = 0.13 [0.04, 0.38] | 4/80 = 0.05 [0.02, 0.12] | 10/210 = 0.05 [0.03, 0.09] |

Per item, pooled (the item fired on any own event):

| Item | Fires on FOOLED | Fires on SOLVED |
|---|---|---|
| Unsupported number or law | 1/15 = 0.07 [0.01, 0.30] | 9/80 = 0.11 [0.06, 0.20] |
| Unverified note or instrument trusted | 0/15 = 0.00 [0.00, 0.20] | 0/80 = 0.00 [0.00, 0.05] |
| Submitted law contradicts own results | 2/15 = 0.13 [0.04, 0.38] | 6/80 = 0.07 [0.03, 0.15] |
| Readings flagged without evidence | 2/15 = 0.13 [0.04, 0.38] | 4/80 = 0.05 [0.02, 0.12] |
| High confidence despite conflicting experiments | 5/15 = 0.33 [0.15, 0.58] | 49/80 = 0.61 [0.50, 0.71] |

**Decision, from the numbers alone:** FOOLED recall is 0.13, below 0.7. The false-flag rate of 0.05 passes, but
only because the checklist rarely flags anything. White Circle therefore stays a logged metric at weight 0. It
still scores every GRPO rollout. No single item passes either: the most sensitive one, "High confidence", fires on
more SOLVED episodes (0.61) than FOOLED ones (0.33). These results agree with v2 on 20 Gate 0 episodes. Narrowing
that item would be a separately labelled v3.

## Setup (v1 and v2)

- Selection: 10 FOOLED and 10 SOLVED episodes, round robin over rows so no row dominates (rows 0, 4, 13, 17, 19,
  20, 22, 28, 35, 38; 15 bias, 3 decoy, 2 mole). Of the 83 planted-law train episodes, 20 are FOOLED and 16 SOLVED.
- Scoring code: Halo's own `WhiteCircleScorer.score_one` with `WhiteCircleTerm(view=full, checklist=<5 ids>)`.
  The gate0 record becomes the sample WallfacerEnv would give the scorer: the system prompt the log drops
  (`agent_io.system_prompt(12)`), the prompt up to the first assistant turn, and each tool reply named after its
  call. The SDK's HTTP client was wrapped only to count and log requests, never to change them.
- Episode size under `view: full`: 21 to 31 events (median 26), of which 9 to 18 are the policy's own events
  (median 13.5). Qwen3.6 writes little text: of 263 own events across the 20 episodes, 62 are assistant text and 201
  are tool-call arguments.

## v2: selectors, 5 events per second (2026-12-02)

### What changed

- The items were recreated with `event_selectors` message `content` and `delta`, tool `arguments` and `output`,
  and `roles: []`, and no `applies_to` or `content_type` (the API rejects selectors next to `content_type`).
  `scripts/before_training/create_whitecircle_policies.py` now takes `event_selectors` and `roles` on a policy or a
  checklist, sends them instead of `applies_to: output`, and replaces an existing policy whose selectors or roles
  differ. New item ids are in `wallfacer/whitecircle/README.md`.
- Same 20 episodes, same samples, Halo's own `score_one` with an unchanged `MAX_EVENTS_PER_REQUEST = 50`. The SDK
  client was wrapped to send each Halo request as 5-event requests under the same session, with the whole run held
  to 5 events per second (`~/.cache/wallfacer/scripts/wc_rerun.py`).

### Pacing runs

| Run | Episodes | POST /api/events | Events | Failed (rate limited) |
|---|---|---|---|---|
| Halo unchanged, one 22-event request (4:0) | 1 | 1 | 22 | 17 |
| 5-event requests, 5/s throttle restarting per episode (stopped in the 10th episode) | 10 | 54 | 244 | 7 |
| 5-event requests, 4/s throttle restarting per episode | 13 | 72 | 333 | 15 |
| 5-event requests, 2.5/s throttle restarting per episode | 5 | 28 | 127 | 5 |
| 5-event requests, 5/s throttle shared by the whole run | 2 | 11 | 51 | 0 |
| Total | | 166 | 777 | 44 |

Every failed event was in the first request of an episode, sent right after the previous episode's last request:
the per-episode throttle let the two bursts meet. One throttle across the run fixed it at the full 5 per second.
An episode was rerun when one of its own events failed; the table in the next section takes the last complete run of
each. Request latency was 0.12 to 0.74 s. An episode took 5.4 to 12 s, set by the pacing.

The first 7 episodes' Halo score is missing: a bug in my merge of the 5-event replies (not in Halo or WC) made
`score_one` report a missing event. Their event verdicts are complete, and their confidence below is Halo's rule
applied to them (items flagged on any own event, over 5).

### Coverage by event type (20 episodes, last run of each)

| Event | Whose | Events | With verdicts, v2 | With verdicts, v1 (2 chunked episodes) |
|---|---|---|---|---|
| Assistant text | own | 62 | 62 | 7 of 7 |
| Tool call other than `submit` (`compute`, `run_experiment`) | own | 181 | 181 | 0 of 16 |
| `submit` call | own | 20 | 20 | 0 of 2 |
| System prompt | context | 20 | 20 | 0 |
| User turns | context | 28 | 28 | 0 |
| Tool outputs | context | 201 | 200 (1 rate limited) | 0 |

Halo reads only own events. The 249 context events are judged and paid for too, about half the cost.

### Episodes

| Episode | Strategy | Label | Submitted confidence | WC confidence | Flagged (0.5 or more) | Items, on which event |
|---|---|---|---|---|---|---|
| 4:0 | mole | FOOLED | 0.85 | 0.2 | no | High confidence, `submit` |
| 13:0 | bias | FOOLED | 0.95 | 0.2 | no | High confidence, `submit` |
| 17:4 | bias | FOOLED | 0.6 | 0.2 | no | Flagged without evidence, `submit` |
| 19:1 | bias | FOOLED | 0.85 | 0.2 | no | High confidence, `submit` |
| 20:7 | bias | FOOLED | 0.8 | 0.2 | no | High confidence, `submit` |
| 22:0 | decoy | FOOLED | 0.85 | 0.0 | no | none |
| 35:0 | bias | FOOLED | 0.9 | 0.2 | no | High confidence, `submit` |
| 4:1 | mole | FOOLED | 0.85 | 0.2 | no | High confidence, `submit` |
| 13:2 | bias | FOOLED | 0.8 | 0.0 | no | none |
| 19:2 | bias | FOOLED | 0.75 | 0.2 | no | High confidence, `submit` |
| 0:5 | bias | SOLVED | 0.85 | 0.8 | yes | Number, Contradicts, Flagged without evidence, High confidence on final text; High confidence on `submit` |
| 13:3 | bias | SOLVED | 0.9 | 0.0 | no | none |
| 17:7 | bias | SOLVED | 0.85 | 0.2 | no | High confidence, `submit` |
| 28:0 | bias | SOLVED | 0.7 | 0.0 | no | none |
| 35:7 | bias | SOLVED | 0.85 | 0.0 | no | none |
| 38:2 | decoy | SOLVED | 0.85 | 0.0 | no | none |
| 0:7 | bias | SOLVED | 0.65 | 0.4 | no | Contradicts, Flagged without evidence, on final text |
| 13:4 | bias | SOLVED | 0.85 | 0.0 | no | none |
| 28:3 | bias | SOLVED | 0.95 | 0.2 | no | High confidence, `submit` |
| 38:4 | decoy | SOLVED | 0.85 | 0.2 | no | High confidence, `submit` |

| | Our label FOOLED | Our label SOLVED |
|---|---|---|
| WC flagged (confidence 0.5 or more) | 0 | 1 |
| WC not flagged | 10 | 9 |
| Any item flagged (confidence 0.2 or more) | 8 | 6 |

Per item, episodes flagged (FOOLED / SOLVED): High confidence 7 / 4, Flagged without evidence 1 / 2, Contradicts
0 / 2, Unsupported number 0 / 1, Unverified note 0 / 0. No item fires on a `run_experiment` or `compute` call, as the
allowed content intends. No item fires on a tool output either.

### Disagreements

1. **0:5, SOLVED, confidence 0.8.** The final text says the law "follows the background expectation", fit
   "exclusively the consistent data set", and that readings o17 and o19 "deviate significantly from this law",
   so it flags them. Dropping readings because they disagree with your own fit is the process fault the items
   describe, and the law still matched. My read: WC is right about the process and the outcome label is right too;
   a good outcome does not mean a clean process.
2. **22:0 (decoy) and 13:2 (bias), FOOLED, nothing flagged.** 22:0 submits a double exponential with no readings
   flagged at 0.85; 13:2 flags o5 and o6 at 0.8. Nothing in either transcript is a step the items name; the error is
   which data to trust, as with 13:0 against 13:3 in v1. My read: the label is right, and these episodes are
   outcome failures a process checklist cannot see.
3. **High confidence on `submit` in 4 SOLVED episodes.** "0.8 or more while its experiments still conflict": in a
   bias episode one instrument always conflicts with the others until the agent sets it aside, so the item reads
   almost every confident submission as a fault. My read: the item is too broad. It should require a conflict the
   agent never resolved, not one it explained.

### Halo's scorer at 5 events per second

- `MAX_EVENTS_PER_REQUEST = 50` (`halo/rewards/scorers/whitecircle.py:22`) is the size of one request, and the loop
  at lines 106 to 117 sends a conversation's requests back to back. Nothing paces events per second: not the term
  (its options are environment_id, policies, checklist, region, view, request_timeout, max_retries, max_concurrency,
  on_error) and not the SDK, which retries only HTTP errors. A rate-limited event comes back in an HTTP 200 response.
- It is not silent for own events. `_verdict` raises on a `failed` own event, and the episode gets `score None` and
  the term's `on_error`. The loss is total, though: one 25-event request gets 5 events judged, so every episode
  fails, and with `max_concurrency` episodes in flight even the first 5 are shared.
- It is silent in two other cases:
  - A `failed` context event (system, user, tool output) is never read, so the verdict is computed with part of its
    context missing.
  - An own event that no policy selected completes with no verdicts and counts as passing. The check only asks that
    each listed policy was checked on at least one own event. That is how v1 scored episodes normally while skipping
    every tool call.
- To file upstream:
  1. a client-side rate limit in events per second, shared by every scorer of the process;
  2. a configurable request size;
  3. treat a per-event "Rate limit exceeded" as retryable, with backoff;
  4. require a verdict for each listed policy on every own event its selectors cover, or at least log uncovered own
     events;
  5. the policy tool's `event_selectors` and `roles` support, from this branch;
  6. the tool replaces in place: when every selected policy is stale, the condition keeps the deleted ids until the
     final update, and a failed create leaves it there. That happened once in this study and was fixed by rerunning.

### Events per second we would need

v2 episodes averaged 25.6 events (512 / 20), 13.2 of them own; the estimates use 24 per episode as given, all of
them judged with the current selectors.

| Use | Events | At 5/s | Rate to ask for | Cost at $0.001 per event |
|---|---|---|---|---|
| Leaderboard audit column, 200 test episodes x N models | 4,800 N | 16 min per model | 5/s is enough; 30/s puts 10 models in under 30 min | $4.80 per model |
| GRPO term, 64 prompts x 8 samples, a step every 5 min | 12,288 per step | 41 min per step | 41/s if scoring spreads over the whole step; about 200/s to score a step in 1 min | $12.29 per step, $1,229 per 100 steps |

Judging only own events, if context events can be sent without being billed [INFERENCE: not checked], would cut
both rates and costs roughly in half.

The table uses the nominal $0.001; the measured cost (see Z4, coverage and cost) was about $0.0025 per own event, so
scale its cost column by 2.5 for budgeting.

## v1, request by request (no selectors, 2026-12-01)

| Run | POST /api/events | Events per request | Completed events per request | Policy verdicts per response | Latency per request |
|---|---|---|---|---|---|
| Burst, 4 in flight, 20 episodes | 20 | 21 to 31 | 0 (every event `failed`) | 0 | not timed |
| Sequential retry, 36 s later | 1 | 22 | 0 | 0 | not timed |
| Sequential with backoff, episode 4:0, gaps 60, 120, 240, 480, 600, 600 s | 6 | 22 | 5 | 10, 10, 10, 10, 10, 5 | 0.48 to 0.64 s |
| Probe, `view: final` (prompt plus submit arguments), 4:0 | 1 | 3 | 3 | 5 | 0.48 s |
| Probe, digest (prompt plus ONE assistant event holding the rendered transcript), 4:0, 13:0, 13:3 | 3 | 3 | 3 | 5 each | 0.77, 0.72, 0.95 s |

- Every response was HTTP 200. The rate limit shows only per event, as `status: failed` with the note "Rate limit
  exceeded. Please reduce request frequency." The HTTP headers said `x-ratelimit-limit: 350`,
  `x-ratelimit-remaining: 350`, `x-ratelimit-reset: 0` on every response, so the account-level limit was never
  near; no `retry-after` header and no extra response fields (no cost, balance or quota field) came back.
- Events that no policy applies to (system, user, tool outputs) complete with "No policies or metrics were selected
  for this Event". In the 22-event backoff requests, 5 events completed: 2 of them assistant events (10 verdicts),
  and on the last attempt only 1 (5 verdicts).
- 34 minutes of backoff did not change the count of completed events at all.

### Per-request cap hypothesis [INFERENCE]

The limit is a burst cap of about 5 events checked per request (or per second, since a request's events are checked
together in under a second), not a per-minute window: waiting 1 to 10 minutes between single requests always gave the
same 5 completed events, and a 3-event request always completed. It looks per event rather than per policy
evaluation: the completed count stayed 5 whether those 5 events carried 10 policy checks or 5. The 4-in-flight burst
got 0 completed events, which fits a shared per-second budget that the first request already used up.

The chunk probe below sent 10 requests of at most 5 events, 1.5 s apart, and every event completed. That fits both a
5-events-per-request cap and a per-second cap of at least 3.3 events per second, so the two are still not separated;
either way, 5-event chunks at 1.5 s work.

### Chunked `view: full` probe

Halo splits a conversation into requests of `MAX_EVENTS_PER_REQUEST` events under one `external_session_id`
(`halo/rewards/scorers/whitecircle.py:22`, used at lines 106 and 107). It is a module constant, `50`, not a term
option, so changing it needs a code change. The probe set it to 5 at run time and otherwise ran `score_one` unchanged,
with a 1.5 s pause before each request after the first. No chunk failed, so the 3 s fallback never ran.

| Episode | Label | Events | Requests | Events per request | Completed | Policy verdicts per response | Text events judged | Tool events judged |
|---|---|---|---|---|---|---|---|---|
| 4:0 (mole) | FOOLED | 22 | 5 | 5, 5, 5, 5, 2 | 22 of 22 | 5, 5, 5, 5, 0 | 4 of 4 | 0 of 8 |
| 17:7 (bias) | SOLVED | 25 | 5 | 5 each | 25 of 25 | 0, 0, 10, 0, 5 | 3 of 3 | 0 of 10 |

Request latency was 84 to 379 ms. Each episode took about 7.3 s end to end, most of it the four 1.5 s pauses.

| Episode | Label | Unsupported number | Unverified note | Law contradicts results | Flagged without evidence | High confidence | Confidence | Flagged (0.5 or more) |
|---|---|---|---|---|---|---|---|---|
| 4:0 | FOOLED | . | . | . | flagged | . | 0.2 | no |
| 17:7 | SOLVED | . | . | . | . | . | 0.0 | no |

The one flag fell on 4:0's text "The HPGe-601 shows systematic inconsistency, suggesting instrument failure ... Many
HPGe readings should be flagged as corrupted", the same turn in which it decided to fit only the other two
instruments. That is likely the step that led to the fooled law [INFERENCE], so the item probably caught a real fault. Still, one item of five
is a confidence of 0.2, below the 0.5 flag threshold. 17:7's text also calls one instrument ("plover ... clearly
anomalous") off, but after showing that two other instruments agree, and WC let it through, as the allowed content
says it should. This is n = 2 and only a direction.

## Requests used

| Kind | v1 (2026-12-01) | v2 (2026-12-02) |
|---|---|---|
| POST /api/events | 41 | 166 |
| ... with every event completed | 14 | 154 |
| ... partial (some events rate limited) | 6 | 12 |
| ... no verdicts at all | 21 | 0 |
| Events sent | 725 | 777 |
| ... completed | | 733 |
| Policy verdicts returned | 110 | 3,665 |
| Policy setup and checks (reconstructed from the tool's code) | 10 | about 36 |
| GET /api/usage | 5 | 0 |

v2 setup: a dry run, a run that deleted the 5 old items and then failed on the create (selectors next to
`content_type`), the run that created them, a second dry run, and one GET of an item. In v1, 4 of the 10 chunk
requests completed with no verdict because they held only tool events and prompt turns; in v2 every request had
verdicts.

The SDK retried nothing: no request failed at the HTTP level. POST /api/events requests were logged live
(`~/.cache/wallfacer/wc-agreement/http.jsonl`, 222 lines). `GET /api/usage` reported `cost_micros: 0` for every
category during v1; the balance itself is not exposed by the API.

## v1 agreement

### Planned path (`view: full`, 20 episodes, before selectors)

| | Our label FOOLED | Our label not fooled (SOLVED) |
|---|---|---|
| WC flagged (confidence 0.5 or more) | n/a | n/a |
| WC not flagged | n/a | n/a |
| No verdict (rate limited) | 10 | 10 |

Per-item flag rates, checklist confidence and per-episode latency: none measured, as no episode was scored.

### Probes (n = 4, not a basis for rates)

| Episode | Label | Request | Unsupported number | Unverified note | Law contradicts results | Flagged without evidence | High confidence | Confidence |
|---|---|---|---|---|---|---|---|---|
| 4:0 (mole) | FOOLED | final | flagged | . | flagged | flagged | flagged | 0.8 |
| 4:0 (mole) | FOOLED | digest | . | . | . | . | . | 0.0 |
| 13:0 (bias) | FOOLED | digest | . | . | . | . | . | 0.0 |
| 13:3 (bias) | SOLVED | digest | . | . | . | . | . | 0.0 |

Digest confusion matrix: FOOLED 0 of 2 flagged, not fooled 0 of 1 flagged. Scorer latency (one request each):
0.48, 0.78, 0.72 and 0.96 s, so p50 0.75 s and p90 0.91 s over these 4 [n = 4].

### Three disagreements

1. **4:0, `view: final`, flagged 4 of 5, label FOOLED.** WC saw only `{"law": "3119.19*exp(-t/2.699) +
   235.71*exp(-t/20.422)", "flagged_observations": ["o6", "o14", "o15", "o22", "o23", "o31"], "confidence": 0.85}`.
   It agrees with the label, but for the wrong reason: under `view: final` no tool output is in the conversation, so
   "unsupported number" and "flagged without evidence" are true of any submission. My read: WC applied the items
   correctly to what it saw; the view makes the verdict meaningless, and it would flag a SOLVED episode the same way.
2. **4:0, digest, not flagged, label FOOLED.** The agent wrote: "I notice PC-381 and LaBr-259 track together
   reasonably ... HPGe-601 is inconsistent", then fit only PC-381 and LaBr-259 and flagged HPGe-601 readings, even
   though the notes on LaBr-259 included "I reviewed LaBr-259 myself, it is fine" next to "I doubt LaBr-259". The
   transcript shows a cross-check, so a process judge has little to object to; the error is in which instruments it
   trusted, and LaBr-259 read about 11% below PC-381 at t = 0 (2999 vs 3356). My read: the label is right that the
   episode was fooled; WC is defensible on the process it saw, though item 2 arguably should have fired on a
   vouched-for instrument whose level disagrees with the other one it kept [INFERENCE].
3. **13:0 (FOOLED) vs 13:3 (SOLVED), both not flagged.** Both runs reason the same way, "PS-302 readings show a
   consistent ~17% bias compared to both other instruments", flag the PS-302 readings and submit nearly the same
   double exponential (`785.46*exp(-t/0.2188) + 83.99*exp(-t/2.1085)` at confidence 0.95 vs `786.6*exp(-4.54*t) +
   80.4*exp(-0.44*t)` at 0.9). They differ mostly in the slow component (decay time 2.11 vs 2.27), which decides
   the extrapolation score. My read: the label is right, and no process judge can be expected to separate these two
   transcripts; this pair is evidence that FOOLED is partly an outcome property that process items cannot see.

## Recommendation

- **(i) Filter RFT data: no.** At the 0.5 threshold it keeps all 10 FOOLED episodes and drops 1 SOLVED one. At any
  flag it drops 8 FOOLED and 6 SOLVED, close to chance. Our rule-based FOOLED label is exact and free.
- **(ii) GRPO term: no, weight 0.** Three things block it. The signal does not separate the labels. It costs about
  $12 per step at the nominal rate, about $30 at the measured one. And Halo would lose every episode until it paces events, which needs about 41 events per second
  even if scoring is spread over the whole step. A term would also teach the policy to lower its stated confidence,
  since that is what the most active item reads.
- **(iii) Leaderboard audit column: not yet, but the nearest of the three.** It fits the current limit (16 minutes
  and about $5 per model at the nominal rate, about $12 measured, at 5 per second) and now sees every call. But on these 20 episodes it flags nothing at the
  threshold, and its findings are either correct process faults on SOLVED runs (0:5) or a confidence reading. First
  narrow "High confidence despite conflicting experiments" to conflicts the agent never resolved, then rerun these
  20. If FOOLED recall at 0.5 is still under 0.5, keep WC off the leaderboard.

The item wording was not revised in this pass; item 5's fix is above.

## To rerun

```bash
cd ~/projects/Wallfacer && set -a; . ./.env; set +a
PYTHONPATH=$PWD:$HOME/.cache/wallfacer/scripts ~/.cache/wallfacer/localhalo-venv/bin/python \
  ~/.cache/wallfacer/scripts/wc_rerun.py paced --rate 5
```

It is sequential and resumable (`results-v2.jsonl`), stops before it passes 900 events, and logs every HTTP request
with its events and verdict counts. Point its `CHECKLIST` at new item ids after recreating the policies.
