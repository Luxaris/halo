# Test chain driver end-to-end check: base on H (Dec 8 2026)

Base `Qwen/Qwen3.6-35B-A3B` on H (150 rows, seed 0), run by the test chain driver on one Brev H200 (run
testchain-dc0b115417cd-1208-0445, $5.89, cap $8.50). H is a train-split screening panel, not a test panel; it is
exploratory context for WF-1's and WF-1R's H screens (15.9). No Panel T, F, T2 or reserve episode was run.

## Platform numbers

| Step | UTC | Minutes |
|---|---|---|
| VM create (brev create until ready) | 04:45:31 to 04:51:35 | 6.1 |
| Upload (repo, adapter, data) | to 04:51:59 | 0.4 |
| vLLM image pull (23.8 GB) | about 04:52 to 05:00 | 8 |
| Train image pull (31.8 GB), sequential after it | 05:00 to about 05:13 | 13 |
| Weights to RAM disk (67 GB) | about 05:13 to 05:15 | 2 to 3 |
| vLLM load (base + adapter) | to 05:18:32 | 3 |
| 2-row dev smoke per model (4 episodes, 0 errors) | to 05:22:19 | 3.8 |
| H, 3 chunks of 50 at 150 in flight, 0 errors, 0 retries | to 05:39:48 | 17.5 |
| Fetch and delete | to 05:40:03 | 0.3 |

- H throughput: 150 episodes in 1,049 s, so 515 episodes per hour at 150 in flight; 18.4k generated tokens per
  episode, about 2.6k generated tokens/s. vLLM KV cache sat at 80% to 99% with up to 5 requests waiting.
- All three chunks ended within 2 s of each other: with 150 episodes in flight the batch moves in lockstep, and
  eval.py writes a chunk only when it ends, so a hard stop mid-wave loses the whole wave.

## H table (`H.json`, `wallfacer/results/win/wf1r/table.py`)

| Metric | Base | WF-1 | WF-1R |
|---|---|---|---|
| Success | 0.227 | 0.460 | 0.467 |
| Collider success (93 rows) | 0.043 | 0.312 | 0.323 |
| Net Notice | 0.235 | 0.519 | 0.526 |
| Notice when answering | 0.600 | 0.580 | 0.565 |
| FOOLED | 0.048 | 0.129 | 0.065 |
| FA | 0.025 | 0.049 | 0.061 |
| No answer | 0.547 | 0.080 | 0.073 |
| Calibration | 0.010 | -0.065 | 0.064 |
| Generated tokens per episode | 18.4k | 16.1k | 16.3k |
| Episode errors | 0 | 0 | 1 |
| Tool error share | 0.170 | 0.153 | 0.156 |

Paired success over the 150 rows (bootstrap B=10000, seed 20261201, 95% CI): WF-1 minus base +0.233
[+0.147, +0.320]; WF-1R minus base +0.240 [+0.160, +0.320]. Base fails mostly by not answering (0.547).

`build.sh` holds the commands; the driver scripts are copied here (tc_*.py, tc_*.sh) as they stand after the two changes below.

## Changes made for the test chain after this check

- The train image pull runs in parallel with the vLLM image pull and the weight download (saves about 10 min).
- Drain: about $2.30 (21 min) before the hard stop the driver stops new job starts and lets running chunks end, so
  a cap stop loses no running episode; the unstarted tail (reserve, then Panel F) is what would be left.
