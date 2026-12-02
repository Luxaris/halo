Title: [bug] White Circle scorer has no per-second pacing: rate-limited events arrive inside HTTP 200 and whole episodes lose their score

- [x] I'm taking part in the Halo Competition

## Summary

White Circle's promo projects allow 5 policy checks per second (organizers' figure; each event of a request counts as
one check). Halo's scorer sends up to 50 events per request with no pacing. Over-limit events come back in an HTTP
200 as per-event `status: failed`, "Rate limit exceeded. Please reduce request frequency.", which the SDK does not
retry, so with `view: full` every episode of about 25 events fails. Two related gaps are below.

## Environment

- Halo `main` at aece45c1 (`competition` a7d02b5d has the same files); `whitecircle` SDK from the image's extra
- A promo White Circle project, US region; Qwen3.6-35B-A3B episodes of 21 to 31 events under `view: full`

## What happens

1. `halo/rewards/scorers/whitecircle.py:22`: `MAX_EVENTS_PER_REQUEST = 50` sets only the request size. The loop at
   lines 106-117 sends a conversation's requests back to back; `max_concurrency` (`terms.py:453`, default 8) runs
   episodes in parallel; `agent-docs/training-methods/grpo/rewards/whitecircle.md:106` says "Halo applies no
   request-rate limit of its own". `max_retries` (line 135) goes to the SDK, which retries HTTP errors only.
   A failed own event raises at lines 147-148, so the episode gets no score and falls to `on_error`.
2. An own event that no policy selected comes back `completed`, unflagged, with no policy verdicts, and counts as a
   pass. Lines 156-165 only check that some policy ran on some own event and that each listed policy ran on at least
   one. This is how every tool call (including the final submit) was skipped unnoticed before selectors (#310).
3. `scripts/before_training/create_whitecircle_policies.py:120-129`: when every policy the condition selects is
   stale, `kept` is empty, so the condition is not updated (line 125) and the stale policies are deleted (line 129)
   while the condition still points at them. If a create then fails (lines 131-140), the run stops with the condition
   selecting only deleted ids. The docstring at lines 106-108 says this never happens. PR #311 keeps this path.

## Measured (one promo project, 2026-12-01/02)

- One unchanged 22-event request: 17 of 22 events failed with the rate-limit note.
- 1 to 10 minute gaps between single 22-event requests always completed exactly 5 events.
- 5-event requests under a throttle restarting per episode: 27 of 704 events failed, all in an episode's first
  request (it met the previous episode's last). One 5 events/s throttle shared by the whole run: 0 of 51 failed.
- Setup: a run deleted all 5 old items, then failed on create (selectors sent next to `content_type`).

## Minimal repro

1. `view: full` term on a promo project; score one sample of 25+ events with `WhiteCircleScorer.score_one`.
   Expected a score; got `score None`, error "no verdict (status 'failed'): Rate limit exceeded...".
2. Copy `test_sync_that_fails_midway_leaves_the_condition_on_existing_policies` (`tests/cpu/rewards/test_whitecircle.py:533`)
   but give `p_cmd` other rules too (`_policy("Command injection", "other rules")`): `selected_policies_exist()` is false.

## Workaround we used

Wrapped the SDK client to split each Halo request into 5-event requests under the same session, paced by one
5 events/s throttle for the whole process. Reran setup by hand after the failed create. Selectors as in #310.

## Suggested fix

1. A process-wide events-per-second limiter (term option, for example `events_per_second`), shared by every
   scorer and term in the process, not per episode.
2. A configurable request size (`max_events_per_request`, default 50).
3. Treat a per-event "Rate limit exceeded" as retryable: resend only the failed events with backoff.
4. Coverage check: raise (or log and count) when an own event that a listed policy's selectors cover has no verdict.
5. Policy tool: create the replacements first, repoint the condition, then delete the stale ids.
