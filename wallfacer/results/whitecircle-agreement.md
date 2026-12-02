# White Circle as a process judge: agreement study

Date: 2026-12-01. Environment `<WHITECIRCLE_ENVIRONMENT_ID>` (us). Checklist `wallfacer-epistemics`, 5 items
(`wallfacer/whitecircle/policies.json`). Episodes: Gate 0 logs of Qwen3.6-35B-A3B on TRAIN rows only, planted-law
strategies (bias, decoy, mole), labelled by `wallfacer/leaderboard.py` (`normalize`, section 3.2 outcomes) against
`~/.cache/wallfacer/data/v1/train.jsonl`, the rows Gate 0 ran on.

## Result in one line

The study could not run as designed. Halo's `view: full` path sends 21 to 31 events per episode in one request, and
this account's White Circle limit checked only 5 events per request; the rest came back `failed: Rate limit exceeded`.
No episode got a verdict on the planned path, so there is no confusion matrix. Two later probes show a way around the
limit and a second, worse problem:

- Halo's own chunking with 5 events per request and 1.5 s between requests gets every event judged (2 of 2 episodes).
- **White Circle never judges tool events.** Only assistant text messages got policy verdicts; tool-call arguments,
  including the `submit` call with the law, the flagged readings and the confidence, got none. For Qwen3.6, 201 of the
  263 events WC should judge are tool calls. Halo's scorer does not notice: it fails only when no own event has any
  verdict, so an episode whose text WC judged scores normally while its actions go unchecked.
- A 3-event "transcript digest" request also completes, and flagged nothing on 3 of 3 episodes, 2 of them FOOLED.

## Setup

- Selection: 10 FOOLED and 10 SOLVED episodes, round robin over rows so no row dominates (rows 0, 4, 13, 17, 19,
  20, 22, 28, 35, 38; 15 bias, 3 decoy, 2 mole). Of the 83 planted-law train episodes, 20 are FOOLED and 16 SOLVED.
- Scoring code: Halo's own `WhiteCircleScorer.score_one` with `WhiteCircleTerm(view=full, checklist=<5 ids>)`.
  The gate0 record becomes the sample WallfacerEnv would give the scorer: the system prompt the log drops
  (`agent_io.system_prompt(12)`), the prompt up to the first assistant turn, and each tool reply named after its
  call. The SDK's HTTP client was wrapped only to count and log requests, never to change them.
- Episode size under `view: full`: 21 to 31 events (median 26), of which 9 to 18 are the policy's own events
  (median 13.5). Qwen3.6 writes little text: of 263 own events across the 20 episodes, 62 are assistant text and 201
  are tool-call arguments.

## What happened, request by request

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

| Kind | Count |
|---|---|
| HTTP requests in total, failures included | 56 of the 80 ceiling |
| POST /api/events | 41 |
| ... fully completed (verdicts on every event) | 14 |
| ... partial (some verdicts, some events rate limited) | 6 |
| ... no verdicts at all | 21 |
| Policy setup (GET /api/conditions 2, GET /api/policies 2, POST /api/policies 5, POST /api/conditions 1) | 10 |
| GET /api/usage | 5 |
| Requests that returned at least one policy verdict (the 40 cap) | 16 |
| Policy verdicts returned in total | 110 |
| Events sent in total | 725 |

The 14 fully completed requests are 4 single-request probes and 10 chunks; 4 of the 10 chunks completed with no
verdict because they held only tool events and prompt turns.

The SDK retried nothing: no request failed at the HTTP level. The setup counts are reconstructed from the tool's code,
the rest were logged live (`~/.cache/wallfacer/wc-agreement/http.jsonl`). `GET /api/usage` reported `cost_micros: 0`
for every category during the run; the balance itself is not exposed by the API.

## Agreement

### Planned path (`view: full`, 20 episodes)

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

- **(i) Filter RFT data: no.** With Halo's code as it is, `view: full` returns no verdict on our episodes under this
  account's limit. With 5-event chunks it returns verdicts, but only on assistant text, so the submitted law, flags
  and confidence are never judged; the one FOOLED episode scored 0.2, under the threshold. The digest path missed 2
  of 2 FOOLED episodes. Our rule-based FOOLED label already gives the exact signal for free.
- **(ii) GRPO term: no, weight 0 for now.** It would need two things first. (a) Tool calls judged: as it stands, a
  policy learns that WC only reads its prose and can stop writing it, which Qwen3.6 mostly does already (62 of 263
  judged events are text). (b) A chunk size below 50: the constant at `whitecircle.py:22` would have to become a term
  option. Throughput then: at 5 events per 1.5 s, a 25-event episode takes about 7 s per scorer, so 8 in flight
  (`max_concurrency`) only works if the limit is per request and not per second [INFERENCE: untested]. With
  `view: final` the items flag almost any submission because the evidence is not in the conversation. If both
  problems are fixed and a rerun of the 20 episodes shows FOOLED recall of at least 0.7 with a false-flag rate on
  SOLVED of 0.2 or less, start at weight 0.1 next to the outcome reward, as a shaping term only.
- **(iii) Leaderboard audit column: not yet.** Throughput is fine for an audit (a few hundred episodes, chunked and
  sequential, take well under an hour), but WC skips every tool call, and that is where our agents act. Revisit
  after a rerun once tool events are judged.

The item wording was not revised: with 2 chunked full-view verdicts, there was no disagreement pattern to revise
against.

Questions for White Circle: (1) is the 5-event limit per request or per second for this account; (2) how a policy is
made to apply to `tool` events (the tool creates policies with `content_type="any"` and `applies_to="output"`, and
tool events still got none).

## To rerun once the limit is lifted

```bash
cd ~/projects/Wallfacer && set -a; . ./.env; set +a
PYTHONPATH=$PWD ~/.cache/wallfacer/localhalo-venv/bin/python ~/.cache/wallfacer/scripts/wc_agreement.py score \
  --tag v1 --checklist <the 5 ids from wallfacer/whitecircle/README.md>
```

It is sequential and resumable, backs off on rate-limited responses, stops at 40 verdict requests or 80 HTTP
requests, and logs every HTTP request with its events and verdict counts.
