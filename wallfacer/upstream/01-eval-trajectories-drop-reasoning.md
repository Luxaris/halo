Title: [bug] Saved eval trajectories drop the assistant's reasoning, so RFT/SFT on them trains an empty think block

- [x] I'm taking part in the Halo Competition

## Summary

`eval_env.py --save_trajectories` writes each assistant turn without its reasoning. The rollout has it
(`Message.thinking`), but the trajectory serializer never asks for it, so rejection-sampling fine-tuning on saved
eval rollouts loses the chain of thought.

## Environment

- Image tag: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, eval served by `vllm serve` in the Halo vLLM image
- Halo commit: `main` at aece45c1 (`competition` a7d02b5d has the same files)
- Model: Qwen/Qwen3.6-35B-A3B, a reasoning model (`reasoning_content`)

## What happens

- `halo/environments/rollouts/eval_runner.py:61-64`: `_serialized_message` calls `message.to_dict()` and adds only
  `_SERIALIZED_TURN_FIELDS` (line 54: `thinking_cap`, `reasoning_tokens`, cut tool calls).
- `halo/environments/episodes/messages.py:85-97`: `to_dict(include_thinking=False)` adds `thinking` /
  `reasoning_content` only when `include_thinking` is true, so the default drops it.
- `serialize_trajectory` (`eval_runner.py:67-79`) uses `_serialized_message` for every message (line 72).

On our unchanged Halo eval of 64 dev episodes (Qwen3.6-35B-A3B, thinking on), 0 of 700 saved assistant turns had
`reasoning_content` or `thinking`.

## Expected

An opt-in way to keep each assistant turn's reasoning in the trajectory file, under the keys the chat templates
already read (`REASONING_KEYS`, `messages.py:15`), so a saved rollout can be re-rendered for SFT as it was sampled.
The default can stay as it is, since keeping CoT out of eval records looks deliberate.

## Minimal repro

```bash
python scripts/environments/inference/eval_env.py --env_type <env> --base_url <vllm>/v1 \
  --model Qwen/Qwen3.6-35B-A3B --num_examples 1 --save_trajectories /tmp/t.jsonl
python -c "import json; ms=[m for l in open('/tmp/t.jsonl') for m in json.loads(l).get('messages',[]) \
  if m['role']=='assistant']; print(len(ms), sum('reasoning_content' in m for m in ms))"
# prints "<N> 0": no assistant turn carries its reasoning text
```

## Workaround we used

Our eval wrapper has an opt-in `--save_reasoning` that wraps `eval_runner._serialized_message` and adds
`record["reasoning_content"] = message.thinking` when it is set. With it on, 1,773 of 1,785 assistant turns in one
Stage A rollout file carried their reasoning (the other 12 had none). Monkeypatching a private symbol is fragile,
which is why we are asking for a supported switch.

## Suggested fix

Add a flag, for example `eval_env.py --save_reasoning`, threaded to `serialize_trajectory`, which then calls
`message.to_dict(include_thinking=True)` for assistant turns. Write the flag into the `{"type": "meta"}` line so a
reader knows whether a missing reasoning field means "none sampled" or "not saved". One CPU test: a `Message` with
`thinking` serializes without it by default and with both `REASONING_KEYS` under the flag.
