Title: [bug] eval --num_samples > 1 has no per-sample seed: a seed in HALO_EVAL_EXTRA_BODY makes all K samples the same

- [x] I'm taking part in the Halo Competition

## Summary

The standalone eval has no sampling-seed option. The only way to make an eval reproducible is a `"seed"` in
`HALO_EVAL_EXTRA_BODY`, and that body is laid unchanged over every request of every sample. With
`--num_samples K`, the K copies of a row then send the same prompt with the same seed, so on vLLM they come back
(near-)identical and `success@K` quietly measures `success@1`. Nothing warns.

## Environment

- Image tag: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, model served by `vllm serve` (Halo vLLM image)
- Halo commit: `main` at aece45c1 (`competition` a7d02b5d has the same files)
- Model: Qwen/Qwen3.6-35B-A3B, temperature 1.0

## What happens

- `halo/environments/rollouts/eval_runner.py:180-205`: `resolve_eval_extra_body` reads `HALO_EVAL_EXTRA_BODY`
  once. It refuses fields the request writes itself (`model`, sampling fields, ...), but `seed` is not one of them,
  so it passes.
- `eval_runner.py:331`: one `extra_body` is resolved for the whole run.
- `eval_runner.py:339`: every sample's `run_episode(...)` gets that same `extra_body`.
- `eval_runner.py:350`: the K samples of a row are `range(num_samples)` copies of the same call, with no sample index
  reaching the request.
- `scripts/environments/inference/eval_env.py:59`: `--num_samples` ("Episodes per example (success@k)"); there is no
  `--seed`, and the `{"type": "meta"}` line records none.

## Expected

K samples of a row are independent draws, and a seeded eval is still reproducible: sample i of a row gets a seed
derived from the run seed and i.

## Minimal repro

```bash
export HALO_EVAL_EXTRA_BODY='{"seed": 0}'
python scripts/environments/inference/eval_env.py --env_type <env> --dataset <rows.jsonl> \
  --base_url http://localhost:8000/v1 --model Qwen/Qwen3.6-35B-A3B --num_examples 2 --num_samples 4 \
  --save_trajectories /tmp/k4.jsonl
# The 4 episodes of each id have the same first assistant turn; unset HALO_EVAL_EXTRA_BODY and they differ.
```

## Workaround we used

Our wrapper put `"seed"` into `HALO_EVAL_EXTRA_BODY` for reproducibility. For RFT rollouts with `--num_samples K`
we added `--unseeded`, which leaves the seed out so each request samples freshly. That gives diversity but gives up
reproducibility.

## Suggested fix

1. Add `--seed` to the eval; send `seed = hash(run seed, row id, sample index)` per sample (thread the sample index
   from line 350 into `sample()`), and write the run seed into the meta line.
2. Until then, when `num_samples > 1` and `HALO_EVAL_EXTRA_BODY` sets `seed`, refuse (or at least warn) in
   `resolve_eval_extra_body`, the same way it already refuses overlapping fields.
