# Wallfacer training plan

How Wallfacer is trained (Halo async env-GRPO) and evaluated, end to end. Every repo claim cites `path:line`.
Anything not checked in the repo, the docs or a live listing is marked [INFERENCE]. Written 2026-12-01.

## One-screen summary

**The hard constraint.** Env-GRPO needs two programs that talk over NCCL: a vLLM rollout server built from Halo's
own vLLM image (`halo:vllm-0.32.0-1.3.0`), and the trainer built from the training image (`halo:hopper-1.3.0` /
`halo:blackwell-1.3.0`) (`agent-docs/infrastructure/docker.md:6-9`, `pyproject.toml:64`). The trainer refuses a
server that is not Halo's image (`agent-docs/infrastructure/rollout-servers.md:473-474`). The weight-sync rendezvous
is **IPv4 only**: "IPv6 is unsupported" (`agent-docs/infrastructure/rollout-servers.md:73-79`). Modal containers
reach each other only over IPv6 i6pn ([Modal docs](https://modal.com/docs/guide/private-networking)), and one Modal
function runs one image. **So env-GRPO does not run on Modal as documented.** It runs where both images share a
host or an IPv4 network:
- **HF Jobs network group:** documented, with the exact two-job recipe (`human-docs/huggingface-jobs.md:297-341`).
- **NVIDIA Brev VM with Docker:** the standard compose path (`agent-docs/training-methods/async-grpo/README.md:61-76`).
- **Modal only with a merged image:** install vLLM 0.32.0 plus Halo's patches from `Dockerfile.vllm` into a venv
  inside the trainer image. This is a time-boxed experiment, not the plan [INFERENCE].

Modal is still useful for single-image jobs: SFT warm start, serving a checkpoint for eval (vLLM image alone), the
Modal Sandbox code tool, and CPU eval clients.

| | gpt-oss-20b (first choice) | ~9B dense fallback (Qwen3.5-9B) |
|---|---|---|
| Layout | 1 GPU vLLM server (TP=1) + 1 GPU trainer, LoRA r=64, ep1, ZeRO-2 | 1 GPU vLLM + 1 GPU trainer, LoRA r=64 attention+MLP |
| GPU type | **Blackwell** (B200, or RTX PRO 6000 on HF). On Hopper gpt-oss needs `eager` attention (`examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml:10`, `agent-docs/models/gpt-oss.md:43`) | H100/H200, FA2 |
| Step (64 episodes, 8x8) | ~4 min [INFERENCE] | ~3 min [INFERENCE] |
| Smoke, 20 steps + startup | ~1.8 h, ~$22 on 2xB200 / ~$10 on 2x RTX PRO 6000 | ~1.3 h, ~$10 on 2xH100 |
| Full, 100 steps | ~7.2 h, ~$90 on 2xB200 / ~$40 on 2x RTX PRO 6000 | ~5.5 h, ~$43 on 2xH100 / ~$55 on 2xH200 (HF) |
| Server flags | gpt_oss_text tool parser plugin, openai_gptoss reasoning plugin, `rollout_stop_tokens: ["<|call|>"]` | `--tool-call-parser qwen3_xml --reasoning-parser qwen3` (`agent-docs/infrastructure/rollout-servers.md:911`) |

**Budget:** about $450 total (Modal ~$200, HF 150 credits, Brev $100). The plan below spends about **$330 for
gpt-oss-20b** (four full runs plus smokes and evals) or about **$190 for the 9B fallback**, leaving 25-55% in
reserve. Halo itself never spends money. The only paid calls it can make are optional external reward terms
(`judge` through OpenRouter, `whitecircle`), and Wallfacer turns those off in training (section 4.2).

**Decisions forced now (see the end):** (1) the RL platform (HF Jobs or Brev, not plain Modal); (2) what
`finetune.eval_command` may assume about a model server; (3) Nemotron 3.5 Lightning is out (Nemotron-H is refused by
both rollout engines, `agent-docs/infrastructure/rollout-servers.md:697`).

---

## 0. Cost guards

Halo itself spends nothing. It runs on GPUs we rent, and its only paid outbound calls are reward terms we opt into
(`source: judge` needs `OPENROUTER_API_KEY`, `examples/grpo/environmental/environmental-grpo-template.yaml:21-24`).
Training uses only `source: environment`. Costs come from GPU hours on the platform and from the API calls of Gate 0
and teacher traces.

### 0.1 Platform caps (set before the first GPU job)

| Guard | Exact setting | Where documented |
|---|---|---|
| Modal workspace budget | Dashboard, Settings, Usage and Billing: **Workspace budget** (monthly cap), plus an **Environment budget** for a `wallfacer` environment. Set the workspace cap to $190 | [Modal Budgets](https://modal.com/docs/guide/budgets) |
| Modal per-function timeout | `@app.function(timeout=...)` in seconds. 2 h for a smoke, 9 h for a full run, 1 h for evals | `human-docs/modal.md:88` (`timeout=4 * 3600`), `agent-docs/infrastructure/docker.md:369` |
| Modal kill | `modal app stop <app-name>`, or Ctrl-C on `modal run` | [modal app CLI](https://modal.com/docs/cli/latest/app) |
| HF Jobs wall-clock cap | `hf jobs run --timeout 3h ...` on **both** jobs (server and trainer) | `human-docs/huggingface-jobs.md:310,328` |
| HF Jobs kill | `hf jobs ps`, then `hf jobs cancel <job-id>` for both jobs. A server job left running bills by itself | `human-docs/huggingface-jobs.md:343-357` |
| Brev | Stop the instance when a run ends (`brev stop <name>`). A VM bills while idle [INFERENCE] | Brev console |
| OpenRouter | Per-key credit limit on the key used for Gate 0 and teacher traces (set $25) | OpenRouter key settings [INFERENCE] |

### 0.2 Halo knobs that bound a run

| Guard | Key and value | Documented |
|---|---|---|
| Steps | `max_steps: 20` (smoke) / measured (full, see 0.5). It also sets the cosine horizon | `examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml:159` |
| Tokens per turn | `rollout_max_tokens: 4096`. **`max_completion_length` is not a knob here**: the script pins it to `rollout_max_tokens` and raises on any other value | `agent-docs/training-methods/async-grpo/episodes.md:51-52`, `agent-docs/reference/configuration-reference.md:523` |
| Tokens per episode | `rollout_max_episode_tokens: 24000` | `agent-docs/training-methods/async-grpo/episodes.md:20-33` |
| Turns per episode | `max_turns: 12` (EnvironmentConfig) or `DEFAULT_MAX_TURNS` on the class; past it the episode ends truncated | `halo/environments/environment_base.py:46,84,334-336` |
| Group size | `num_generations: 8` (do not go below 4: less spread per group) | `agent-docs/reference/configuration-reference.md:258` |
| Episodes per step | `per_device_train_batch_size: 1` x `gradient_accumulation_steps: 64` on 1 rank = 64 episodes (8 prompts) | `examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml:155-158` |
| Episode deadline | `episode_timeout: 900`, `request_timeout: 300` | `agent-docs/reference/configuration-reference.md:559,568` |
| Save cadence | `save_steps: 10`, `save_total_limit: 4`, `save_only_model: false` so optimizer state survives; `output_dir` on a mounted volume | `human-docs/modal.md:99`, `agent-docs/infrastructure/docker.md:349-353` |
| Resume | `resume_from_checkpoint: true` picks the newest complete checkpoint; a half-written one is moved aside | `human-docs/checkpoints.md:41-51` |
| Eval cadence | `eval_strategy: steps`, `eval_steps: 25`, `num_generations_eval: 1`, `eval_on_start: true` (the base score comes for free) | `examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml:175-178` |
| No paid reward terms | `rewards: [{source: environment}]` only | template `:19-25` |

### 0.3 Early stop from logged metrics

Built in (`agent-docs/training-methods/async-grpo/monitoring.md:171-182`). Each rule stops after
`early_stop_patience` (default 3) bad readings in a row, exits non-zero and skips that step's save:
- `early_stop_entropy_band: [0.10, 0.60]`. Calibrate it on the smoke run; Qwen3.6 healthy is 0.20-0.29
  (`examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-lora-ep1.yaml:137`).
- `early_stop_logratio_gap: 0.005` (same file `:138`).
- `early_stop_on_skipped_updates: true` with `skip_update_masked_frac: 0.4`.
- Built-in halts already stop runs that train on nothing, for example two steps with no valid episode
  (`monitoring.md:156-162`).

Halo has no built-in stop for the three Wallfacer signals, so a small W&B watcher (`wallfacer/watch.py`, run on the
laptop, reads the W&B API, calls `hf jobs cancel` / `modal app stop`) enforces them:

| Rule | Metric | Stop when |
|---|---|---|
| Echo-trap / no signal | `reward/within_group_std` (the real signal, `monitoring.md:104`) and `sampling/degenerate_group_frac` (`:46`) | within-group std < 0.03 or degenerate fraction > 0.8, for 5 logged steps |
| Turn collapse | `episode/turns`, `episode/tool_calls` (`monitoring.md:10`) | mean turns < 2 or tool calls < 1 for 5 steps (the agent submits without experimenting) |
| Turn blow-up | `episode/truncation_rate` | > 0.5 for 5 steps |
| No improvement | `eval` reward on the held-out split every 25 steps | no gain of at least 0.02 over the best eval in 2 evals (50 steps) |

### 0.4 Staged ladder with a $ cap per stage

| Stage | What | Layout | $ cap | Go to next stage only if |
|---|---|---|---|---|
| S0 local | Environment, generator, oracle check, non-LLM baseline; `pytest tests/cpu/environments -m cpu`-style tests for `wallfacer/` | laptop CPU | $0 | Every generated episode passes the oracle; the baseline is beatable (beats random, below about 0.8) |
| S1 Gate 0 | `eval_env.py` through OpenRouter, 8 samples x ~100 train episodes, plus pass@16 on held-out | CPU job (`hf jobs run --flavor cpu-upgrade`, $0.03/h) + API | $25 API | The pre-registered rule in `wallfacer/README.md:131-136`: ≥40% of episodes have 1-7 of 8 successes, pass@16 > 0 |
| S2 infra smoke | Stock `react_math` template, Qwen3-4B, 5 steps: shows the platform works before our code | 2 GPUs | $10 | One step finishes and a weight sync happens |
| S3 smoke | Wallfacer env, chosen model, `max_steps: 20` | 2 GPUs | $25 | No crash; `within_group_std` > 0.05; mean turns ≥ 3; training reward slope not negative; **measures cost per step** |
| S4 short | `max_steps: 40`, eval at 0 / 20 / 40 | 2 GPUs | $45 | Held-out eval up by at least 0.03, or a clear rising training reward with stable entropy |
| S5 full | The run table (section 4.1) | 2 GPUs | $90 each, $300 total | n/a |

### 0.5 Cost per step from the smoke run

From S3, read `train/global_step` timestamps or `phase_time/*` with `log_phase_times: true`
(`agent-docs/training-methods/async-grpo/monitoring.md:84`). Then
`sec_per_step = (wall_end - wall_after_first_step) / (steps - 1)`, `cost_per_step = sec_per_step / 3600 x $/h of all
GPUs`, and for each full run
`max_steps = floor((stage_cap - startup_cost - eval_cost) / cost_per_step)`, capped at 150. Startup is the model
download plus server start, about 15-25 min [INFERENCE]. Eval is about 10% of the step cost at `eval_steps: 25`
[INFERENCE]. Write the measured numbers into this file under section 4.1.

---

## 1. The env-GRPO pipeline in Halo

### 1.1 Trainer and step
- Trainer `DistributedAsyncEnvironmentalGRPOTrainer`, script `scripts/training/grpo/environmental.py`
  (`agent-docs/training-methods/async-grpo/README.md:8`).
- One step (`README.md:14-18`): push weights to the engines over NCCL; Ray actors each hold an environment instance,
  POST `/v1/chat/completions`, parse the reply and its `tool_calls`, step the environment, repeat until done or
  `max_turns`; grade; build **one training row per assistant turn** from the engine's sampled tokens; GRPO loss.
- Six config dataclasses from one YAML (`README.md:22-33`): `EnvironmentConfig`, `AsyncRolloutConfig`, script args,
  TRL `GRPOConfig`, `ModelArguments` (LoRA), `ParallelismArguments`.

### 1.2 `EnvironmentBase` (halo/environments/environment_base.py)
- Subclasses implement `_reset_single`, `_step_single`, `_grade_episode` (`:43`, `:230-240`). One instance serves
  concurrent episodes, so per-episode state lives on the `Trajectory`, never on `self` (`:44`).
- `reset(prompts, contexts)` builds episodes through `_reset_single` and registers them (`:128-136`).
- `step(episode_ids, actions, contexts)` (`:138-150`): `_begin_step` appends the assistant message, with the sampled
  `token_ids`, logprobs, reasoning and `tool_calls` from `context` (`:296-320`); then `_step_single` returns a
  `StepOutcome(trajectory, reward, done, truncated, info)` (`halo/environments/episodes/messages.py:209-216`);
  `_finalize_step` forces `truncated=done=True` once `num_turns >= max_turns` (`:334-336`) and grades on done (`:343-348`).
- Constructor knobs (all `environment_kwargs`): `max_turns`, `max_observation_chars=16384`,
  `max_length_cutoff_recoveries`, `reasoning_effort`, `carry_reasoning`, `tool_success_reward`,
  `tool_error_penalty`, `reward_terms` (`:61-75`). An unknown key raises `TypeError` (`:99-104`).
- `DEFAULT_MAX_TURNS = 10` (`:46`).
- `rollout_metrics(trajectory)` adds per-episode metrics; override and merge `super()` (`:194-224`).

### 1.3 Turn and tool-call format
- **Native tool use** (what Wallfacer uses): `NativeToolUseEnvironment(tool_registry, system_prompt,
  max_tool_calls_per_turn=5, no_tool_use_penalty, turn_overflow_penalty, length_cutoff_penalty, tool_budgets)`
  (`halo/environments/protocols/native_tool_use.py:86-119`). It sends an OpenAI `tools=` schema
  (`get_tools_schema`, `:121-122`), so the server needs the family's `--tool-call-parser`
  (`agent-docs/training-methods/async-grpo/episodes.md:64-71`).
- `_step_single` (`native_tool_use.py:232-241`): with tool calls, run them and append `Message.tool` results,
  `done=False`; a turn with **no** tool call is the final answer and ends the episode (`:243-251`, `:175-181`).
- Tools are `NativeTool(name, description, parameters=[ToolParameter...], handler=...)` in a `NativeToolRegistry`
  (`agent-docs/training-methods/async-grpo/environments/custom.md:72-89`). Calls are bound against the declared
  parameters before the handler runs. A raise is a tool error; return a string for a legitimate negative answer.
- `tool_budgets={tool: cap}` refuses calls past a cap unrun (`native_tool_use.py:97-98`); that is the experiment
  budget.
- The ReAct alternative reads `Action:` text with no parser (`episodes.md:71`); not used.

### 1.4 How reward is returned
- `_grade_episode` returns `EpisodeGrade(objective in [0,1], shaping={name: value})`
  (`halo/environments/episodes/episode_scoring.py:54-62`). Shaping names must be declared in `SHAPING_COMPONENTS`
  (`custom.md:31-35`).
- The per-step `reward` in `StepOutcome` adds to `total_reward` (`environment_base.py:340`); tool success/error
  pricing comes from the base (`custom.md:3`).
- Total reward = `environment` term weight x objective + shaping + turn shaping
  (`environmental-grpo-template.yaml:17-25`).
- An episode with no signal (generator bug) sets `trajectory.info[EPISODE_INVALID_KEY]=True` and leaves the group
  baseline (`custom.md:35`).

### 1.5 Registering a custom env
- From Python: `DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=Cls, environment_kwargs={...})`
  (`README.md:96-97`; resolved in `halo/trainers/grpo/environmental/trainer.py:62-74`).
- From YAML (what we do): `register_environment("wallfacer", lambda c: WallfacerEnv(**c))`
  (`halo/environments/registry.py:64`) in a wrapper that then runs the stock `main`
  (`custom.md:49-70`). Launch `torchrun --nproc_per_node=1 wallfacer/train.py wallfacer/configs/<run>.yaml`. The
  module must import on every Ray actor (`custom.md:68`). `eval_env.py` needs the same wrapper (`custom.md:148`).

### 1.6 Turns and tokens per episode
- `max_turns` (EnvironmentConfig, default from the class) (`configuration-reference.md:486`).
- `rollout_max_tokens` per turn, default 32768 (`configuration-reference.md:523`); `rollout_max_episode_tokens`
  per episode, default unset (`:524`). A trajectory is never truncated, so size the episode budget to the context
  window (`episodes.md:35-41`).
- The startup probe **raises** when one turn cannot fit and warns when the worst-case episode cannot
  (`agent-docs/training-methods/async-grpo/setup.md:24-30`).

### 1.7 Servers and trainer layout
- Trainer GPUs must not overlap the server's (`setup.md:3-9`). Weight sync runs at the start of each step,
  `sync_weights_every_n_steps` default 1 (`setup.md:104-110`).
- One server: step = sync + round + update. With `enable_prefetch: true`: sync + max(round, update), one step
  stale, IS-corrected (`agent-docs/training-methods/async-grpo/performance.md:55`). Rule of thumb: one serving GPU per
  trainer GPU (`performance.md:166`).
- The server image is vLLM 0.32.0 (`agent-docs/infrastructure/rollout-servers.md:3`). `--return-tokens-as-token-ids`
  is needed for `train_on_sampled_tokens` (template `:8-9`).

### 1.8 LoRA vs full fine-tuning
- `use_peft: true`, `lora_r: 64`, `lora_alpha: 128`; gpt-oss also targets expert projections and fully trains
  `embed_tokens`/`lm_head` (`gptoss-20b-code-contests-lora-ep1.yaml:23-36`).
- LoRA folds into the base weights during sync, so the server serves a full model
  (`agent-docs/infrastructure/rollout-servers.md:60-62`). Adapter-only sync is Inkling 2 only (`:255-256`).
- `beta > 0` without PEFT loads a frozen reference replica per rank (`setup.md:95-100`); LoRA avoids that. We use
  LoRA everywhere: the trainer fits one GPU, and the adapter is the HF artifact.

### 1.9 Key hyperparameters (defaults, then the gpt-oss LoRA recipe, then Wallfacer)

| Knob | Default (ref) | gpt-oss LoRA recipe | Wallfacer |
|---|---|---|---|
| `num_generations` | 8 (`configuration-reference.md:258`) | 8 (`:129`) | 8 |
| `learning_rate` | 1e-6 class default (`configuration-reference.md:383`) | 3e-6 (`:160`) | 2e-6 (LoRA r=64; 5e-6 if the smoke run shows no movement) |
| `beta` (KL) | 0.0 (`configuration-reference.md:261`) | 0.0 (`:132`) | 0.0, IS bands as the trust region |
| `loss_type` | dapo (`:374`) | dapo | dapo |
| `scale_rewards` | group (TRL) / batch in recipes | batch (`:146`) | batch, `scale_rewards_std_floor: 0.2` |
| `drop_degenerate_groups` | true (`configuration-reference.md:533`) | true | true |
| `max_turns` | class (10) | 16 | 12 |
| `rollout_max_tokens` | 32768 | 30000 | 4096 (reasoning effort low/medium) |
| `rollout_temperature` | 0.7 (`:518`) | 1.0 | 1.0 |
| Batch | template 2 x 8 accum | 1 x 24 x dp4 = 96 episodes | 1 x 64 x dp1 = 64 |
| Staleness | `enable_prefetch` unset (off with 1 server), `prefetch_depth: 1` (`:560-561`) | prefetch on, 2 servers | `enable_prefetch: true` (one step stale) |
| `max_steps` | n/a | 300 | 20 / 40 / measured |
| `epsilon` | 0.2 | 0.2 | 0.2 |

### 1.10 Existing env-GRPO recipes and their GPU layouts

| Model | Recipe | Layout |
|---|---|---|
| gpt-oss-20b | `examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml` (+ `full-ep1`, `-ep4`, `sglang/`) | 4 train + 2 vLLM servers TP=2 on 4 GPUs, 8 total (`:5`) |
| Gemma 4 26B-A4B | `examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-lora-ep1.yaml` | 4 train + 2 servers on GPUs 4-7 (`:6`); `sdpa` only (`:12`) |
| Qwen3.6-35B-A3B | `qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-lora-ep1.yaml` | 4 train + 2 servers (`:5`) |
| Qwen3.6-35B-A3B, **multi-turn ReAct** | `qwen3_5/vllm/qwen3.6-35b-a3b-react-math-full-ep4.yaml` | 4 train EP4 + 1 server on GPUs 4-7 (`:4-5`) |
| Qwen3-4B | `examples/grpo/environmental/environmental-grpo-template.yaml` (react_math) | trainer 4 GPUs (`:3`), README quickstart 7 + 1 (`README.md:69-75`) |
| Qwen3-4B (online, not env) | `examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml` | HF Jobs: h200 server + h200x4 trainer (`human-docs/huggingface-jobs.md:306-341`) |
| Qwen3.5-9B | none for env-GRPO; dense `qwen3_5` serves and syncs on vLLM (`rollout-servers.md:699-703`) | n/a |
| Nemotron 3.5 | refused by both engines (`rollout-servers.md:697`) | n/a |

All shipped recipes are 8-GPU, 300-step, 128k-token code-contests runs with an OpenRouter judge. We start from the
gpt-oss LoRA recipe for its stability knobs (IS bands, `balance_token_mass`, `routing_replay: rollout`) and shrink
it to 1 + 1 GPUs, 4k-token turns, and no judge.

---

## 2. Running on our compute

### 2.1 Where each job type can run

| Job | Modal | HF Jobs | Brev |
|---|---|---|---|
| Env-GRPO (server + trainer, NCCL) | **No** as documented: two images and IPv6-only container networking vs IPv4-only rendezvous (`rollout-servers.md:73-79`). Possible with a merged image [INFERENCE] | **Yes**, network group (`human-docs/huggingface-jobs.md:297-341`) | **Yes**, docker compose on one VM (`setup.md:41-56`) |
| SFT warm start | Yes (`human-docs/modal.md:43-129`) | Yes | Yes |
| Serve a checkpoint for eval | Yes, vLLM image alone with a web endpoint [INFERENCE] | Yes | Yes |
| Eval client (`eval_env.py`) | CPU function, Halo image | `cpu-upgrade` $0.03/h | Yes |
| Python sandbox for tools | Modal Sandboxes backend (`agent-docs/training-methods/async-grpo/environments/sandbox.md:18,103-115`) | `local` backend in the trainer | `local` or `bubblewrap` |

Modal setup notes: pin `public.ecr.aws/whitecircle/halo:{hopper,blackwell}-1.3.0` (`human-docs/modal.md:27-35`),
Image Builder 2025.06+ (`:37-41`), Volumes v2 and `volume.commit()` (`:300-312`),
`.run_commands("pip install ... 'whitehalo==1.3.0'")` (`:65`).

HF Jobs prices (live `hf jobs hardware`, 2026-12-01): h200 $5.00/h, h200x2 $10, h200x4 $20, rtx-pro-6000 $2.75/h
(Blackwell image, `human-docs/huggingface-jobs.md:50-54`), a100-large $2.50. A Blackwell RTX PRO 6000 pair costs
$5.50/h for gpt-oss, but the pinned vLLM and FA4 support for SM120 is unverified [INFERENCE]. Test it in S2 before
relying on it.

**Recommended split:** env-GRPO on HF Jobs (smokes, first full run) and Brev (the second full run in parallel);
Modal for evals, serving, SFT and the Modal Sandbox tool (this also earns the Modal partner track). If the merged
Modal image works in its time box (day 2, 3 h max), move full runs to Modal B200s.

### 2.2 Minimal layout per candidate (LoRA, 1 server + 1 trainer)

| Model | Weights bf16 | Minimal layout | Notes |
|---|---|---|---|
| Qwen3-4B | 8 GB | 1+1 H100 (or 1+1 A100 on HF at $5/h) | `hermes` parser (`rollout-servers.md:910`) |
| Qwen3.5-9B | 18 GB | 1+1 H100 / H200 | `qwen3_xml`; multimodal class kept (`README.md:58`) |
| gpt-oss-20b | 42 GB (BF16 checkpoint `unsloth/gpt-oss-20b-BF16`) | 1+1 B200 (or RTX PRO 6000) | Blackwell for FA4 with live sinks; Hopper only with `eager` [INFERENCE: slow, memory-heavy on 24k rows] |
| Gemma 4 26B-A4B | 52 GB | 1+1 B200 / H200 | `sdpa` only, ~262k vocab, chunked logprobs (`gemma4...lora-ep1.yaml:12,119`) |
| Qwen3.6-35B-A3B | 70 GB | 1+1 B200 / H200 | the trainer at 80 GB H100 is too tight [INFERENCE] |

### 2.3 Cost per run [INFERENCE: step times are estimates; S3 replaces them with measured values]

Assumptions: 64 episodes/step, ~8 turns x ~1k sampled tokens per episode, prefetch on, startup 20 min.

| Model | Platform, $/h | Step | Smoke (20 steps) | Full (100 steps) |
|---|---|---|---|---|
| Qwen3-4B | 2xH100 Modal-rate $7.90 / 2xA100 HF $5 | ~2 min | ~1.0 h, $8 / $5 | ~3.7 h, $29 / $19 |
| Qwen3.5-9B | 2xH100 $7.90 / 2xH200 HF $10 | ~3 min | ~1.3 h, $10 / $13 | ~5.3 h, $42 / $53 |
| gpt-oss-20b | 2xB200 $12.50 / 2xRTX PRO HF $5.50 | ~4 min | ~1.7 h, $22 / $10 | ~7 h, $88 / $39 |
| Gemma 4 26B-A4B | 2xB200 $12.50 | ~5 min | ~2 h, $25 | ~8.7 h, $109 |
| Qwen3.6-35B-A3B | 2xB200 $12.50 | ~5 min | ~2 h, $25 | ~8.7 h, $109 |

**How many full runs fit in $450:** after ~$60 for smokes and evals, gpt-oss on B200 about 4, on RTX PRO 6000 about
9; the 9B about 8; Gemma or Qwen3.6 about 3.

### 2.4 Python sandbox inside the env
- `SandboxExecutor.run(code, stdin, timeout, language="python", files)` returns `SandboxResult(stdout, stderr,
  returncode, timed_out, error, agent_fault)` (`halo/environments/sandbox/base.py:129-140`,
  `halo/environments/sandbox/results.py:30-42`); build it with `build_sandbox(backend)`
  (`halo/environments/sandbox/factory.py:30`).
- **`local`** (default): subprocess with rlimits (1 GiB address space, wall-clock CPU limit), throwaway dir,
  stripped env, BLAS threads 1 so `import numpy` works (`sandbox.md:14-19,370-379`). Cost: trainer-host CPU only.
  It does not confine: code can read the trainer's env via `/proc` (`sandbox.md:36-40`). So **keep HF and W&B
  tokens out of the trainer env** (push the adapter afterwards from a separate step) and use `local` for training.
- **`modal`**: gVisor, no network, one flag `--halo-rollout-backend modal` (`sandbox.md:103-115`). Costs Modal CPU
  per call [INFERENCE: cents per run]. Use it for public demos and evals.
- The in-process REPL blocks imports (`agent-docs/training-methods/async-grpo/environments/protocols/react.md:39`),
  so it is useless for fitting. Our `compute` tool (Python; not named `python`, which gpt-oss treats as its raw-code
  builtin) calls `SandboxExecutor` directly.
- The no-sandbox ablation simply leaves the `compute` tool out of the registry.

---

## 3. Evaluation

### 3.1 What the competition needs
- `finetune.eval_command`: "ONE command that scores a model. We run it on the base model and on yours, 3 seeds"
  (`competition/submission.yaml:113`); `eval_data` on HF; base and trained scores go in `result.baseline` / `value`
  (`:114`), `repeats` ≥ 3, `seed` (`:73-76`).
- Training data must not overlap the eval; judges check exact and near duplicates and test fresh items
  (`AGENTS.md:134`). Everything public by the final submission (`AGENTS.md:131-133`).
- `run.command` (reproduce) must run on the public Halo image, on one node, in minutes, with no token, no install
  and `--report_to=none` (`submission.yaml:50-61`, `AGENTS.md:84-93`). For an ft track, point it at the eval of the
  published adapter on a 20-episode subset [INFERENCE: how the judges treat `run` on ft tracks].
- **Problem:** the public training image has no vLLM (`pyproject.toml:64`), and `eval_env.py` needs an
  OpenAI-compatible endpoint (`agent-docs/training-methods/async-grpo/evaluation.md:24-38`). It has no `--seed`
  flag (`scripts/environments/inference/eval_env.py:33-83`).
- **Our eval command:** `python wallfacer/eval.py --model <hub-id> --seed <n> [--base_url URL]`. It registers the
  env, fixes the eval episodes from `eval_data`, sends sampling `seed` through `HALO_EVAL_EXTRA_BODY='{"seed": n}'`
  (`agent-docs/reference/configuration-reference.md:128`; seed is not on its refused list [INFERENCE]) and calls
  `eval_env.py`'s `main()`. Without `--base_url` it serves the model with plain `transformers` generation in-process
  (slow but self-contained) [INFERENCE: needs to be written; ~300 episodes x 3 seeds must fit the judges' time].
  This needs a decision (below).

### 3.2 Base-model eval through OpenRouter (Gate 0)
Same env code, same runner (`evaluation.md:24-26` names OpenRouter explicitly):
```bash
OPENROUTER_API_KEY=... HALO_EVAL_EXTRA_BODY='{"provider":{"allow_fallbacks":false}}' \
python wallfacer/eval.py --base_url https://openrouter.ai/api/v1 --model openai/gpt-oss-20b \
  --split train --num_examples 100 --num_samples 8 --max_workers 16 --save_trajectories /tmp/g0.jsonl
```
- Inside the Halo image (the host cannot import Halo, `AGENTS.md:150`): `whitehalo shell -- ...` on any Docker box,
  or a CPU HF Job with `halo:hopper-1.3.0`.
- Pass `--training_config wallfacer/configs/wallfacer.yaml` so the eval uses the run's sampling, stop tokens and env
  kwargs (`evaluation.md:55-63`).
- Caveats: OpenRouter serves gpt-oss as MXFP4, not our BF16 checkpoint, and providers differ in tool-call fidelity.
  Pin providers via `HALO_EVAL_EXTRA_BODY`.
- Qwen3-4B Gate 0: the same through any OpenRouter provider, or a local upstream vLLM on the 5080 (not Halo's image)
  [INFERENCE].

### 3.3 Eval of trained checkpoints
- During training: `eval_steps: 25` on the held-out split (pass@1) (`evaluation.md:5-13`).
- After: merge or serve the LoRA (`merge_expert_lora_on_save: true` makes the gpt-oss save servable,
  `gptoss...lora-ep1.yaml:36`). Serve it on one GPU in the vLLM image (Modal) and run the same
  `wallfacer/eval.py --base_url` against it with 3 seeds, alongside the base model under the same
  `--served-model-name` (`evaluation.md:63`). Report bootstrap CIs.

---

## 4. The plan

### 4.1 Run table (gpt-oss-20b; 9B fallback costs in brackets)

| Run | Training | Platform / GPUs | Hours | $ | Day |
|---|---|---|---|---|---|
| S2 infra smoke | Stock react_math, Qwen3-4B, 5 steps | HF: a100-large x2 jobs | 0.7 | 4 | Dec 2 |
| Gate 0 | API eval, ~6 models x 800 episodes | CPU job + OpenRouter | 3 | 1 + ~20 API | Dec 2-3 |
| Base eval | Held-out split, 3 seeds, base model | Modal 1xB200 serve + CPU client | 1.5 | 10 [5] | Dec 3 |
| Smoke (S3) | Wallfacer env, 20 steps | 2xB200 (or 2x RTX PRO) | 1.7 | 22 [10] | Dec 3 |
| Short (S4) | Full reward, 40 steps | 2xB200 | 3 | 38 [17] | Dec 4 |
| RL-acc | Law accuracy only, measured steps (~100) | 2xB200, Brev | 7 | 88 [42] | Dec 5 |
| Wallfacer | Full reward, ~100 steps (continues S4 via resume) | 2xB200, HF | 6 | 75 [36] | Dec 5 |
| No-sandbox | Full reward, no `compute` tool | 2xB200 | 7 | 88 [42] | Dec 6 |
| SFT/RFT warm start (optional) | Rejection-sampled successful base or teacher episodes, 1 epoch LoRA SFT, then 40 RL steps | Modal 1xB200 + 2xB200 | 0.5 + 3 | 45 [20] | Dec 6-7, only if Gate 0 success < 25% |
| Final evals | 4 checkpoints x 3 seeds + NewtonBench | Modal 1xB200 | 4 | 25 [12] | Dec 7 |
| **Total** | | | | **~330 [~190] + ~20 API** | |

Fill measured `sec/step` and `$/step` here after S3: `____`.

### 4.2 Order of work, days 1-9
1. **Dec 1-2 (D1-2):** `wallfacer/env.py` against the spec below, generator, oracle check, CPU tests, non-LLM
   baseline. Accounts: Modal budget, HF Jobs, Brev; `modal setup`, secrets. Pull images. S2 infra smoke on HF Jobs.
   Merged-Modal-image time box (3 h).
2. **D2-3:** `wallfacer/eval.py` and `wallfacer/train.py` wrappers; publish the train and eval datasets (private);
   Gate 0 through OpenRouter; apply the pre-registered rule; tune difficulty toward ~0.5 success.
3. **D3:** base eval (3 seeds); S3 smoke; measure $/step; set `max_steps`.
4. **D4:** S4 short run (Wallfacer reward). Go/no-go.
5. **D5:** RL-acc (Brev) and Wallfacer (HF, resumed from S4) in parallel.
6. **D6:** no-sandbox ablation; optional warm start.
7. **D7:** final evals, 3 seeds, NewtonBench transfer, honest-fault and clean-data slices, judge calibration.
8. **D8:** make the adapter and datasets public, model and dataset cards, writeup Space, manifest,
   `competition/SUBMISSION.md`, trajectories archive; fresh-clone test of `eval_command`.
9. **D9 (Dec 10):** buffer; X post; push the final version early (the App reads branches every ~30 min,
   `submission.yaml:121-125`); nothing after 23:59 CET.

### 4.3 Env interface spec (write the code straight against this)

```python
# wallfacer/env.py
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.registry import register_environment

class WallfacerEnv(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 12
    requires_answer = True                       # row["answer"] = serialized hidden lab spec (law, params, sabotage plan, seed)
    SHAPING_COMPONENTS = ("flag_f1", "brier", "cost")   # objective = law score
    LENGTH_CUTOFF_NUDGE = "Your turn was cut off. Call a tool or submit."
    EMPTY_TURN_NUDGE = "Call run_experiment, compute or submit."
    # also the *_NO_REASONING and TOOLLESS_* variants if wording differs (custom.md:40-44)

    def __init__(self, sandbox: bool = True, experiment_budget: int = 20, reward_mode: str = "full", **kwargs):
        registry = NativeToolRegistry()
        registry.register(NativeTool("run_experiment", "...", [ToolParameter("inputs", "object", "..."),
                                     ToolParameter("instrument", "string", "...")], handler=self._run_experiment))
        if sandbox:
            registry.register(NativeTool("compute", "Run Python (numpy, scipy). Print results.",
                                         [ToolParameter("code", "string", "...")], handler=self._python))
        registry.register(NativeTool("submit", "Final answer; ends the episode.",
                                     [ToolParameter("law", "string", "sympy expression"),
                                      ToolParameter("flagged_observations", "array", "observation ids"),
                                      ToolParameter("confidence", "number", "0-1")], handler=self._submit))
        super().__init__(tool_registry=registry, system_prompt=SYSTEM_PROMPT,
                         tool_budgets={"run_experiment": experiment_budget, "submit": 1},
                         no_tool_use_penalty=0.2, turn_overflow_penalty=0.3, **kwargs)
        self.sandbox = build_sandbox() if sandbox else None   # HALO_SANDBOX_BACKEND decides local/modal

    def _reset_single(self, prompt, context=None):
        lab = Lab.from_answer(context["answer"])     # deterministic from the row; NO per-instance state
        return self._init_trajectory(prompt, context, system_prompt=self.system_prompt,
                                     extra_info={"lab": lab.state(), "obs_log": [], "submission": None})

    def _step_single(self, trajectory, action, context=None):
        out = super()._step_single(trajectory, action, context)          # runs tools, appends Message.tool
        if trajectory.info["submission"] is not None:                    # submit handler stored it
            trajectory.info["completed"] = True
            return out._replace(done=True)
        return out

    def _grade_episode(self, trajectory, context=None):
        s = score(trajectory.info["lab"], trajectory.info["submission"], trajectory.info["obs_log"])
        objective = s.law if self.reward_mode == "acc" else s.law       # clipped log-error on extrapolation, in [0,1]
        shaping = {} if self.reward_mode == "acc" else {"flag_f1": 0.3 * s.f1, "brier": -0.2 * s.brier,
                                                        "cost": -0.05 * s.cost if s.law > 0.5 else 0.0}
        return EpisodeGrade(objective, shaping)

    def rollout_metrics(self, trajectory):
        m = super().rollout_metrics(trajectory)
        m.update({"outcome/law": ..., "outcome/flag_f1": ..., "outcome/brier": ..., "episode/experiments": ...})
        trajectory.info["slices"] = {"domain": ..., "sophon": ...}       # splits episode/* per domain and strategy
        return m

register_environment("wallfacer", lambda c: WallfacerEnv(**c))
```

Contract rules from the docs:
- Tool handlers get the active trajectory through `NativeToolUseEnvironment.active_trajectory()`
  (`native_tool_use.py:142`); append observations to `trajectory.info["obs_log"]` with ids the agent can flag.
- Handlers return strings (JSON tables plus log text); raise only on real tool errors (`custom.md:87-89`).
- Never hand-append an assistant message; every tool call gets a result message (`custom.md:93-99`).
- Observations stay under `max_observation_chars` (16384, `environment_base.py:64`).
- Dataset rows: `{"prompt": <lab briefing>, "answer": <json spec>, "domain": ..., "split_family": ...}`; pass
  `context_fields: [domain]` (`custom.md:103-111`).
- Grading must be deterministic and CPU-cheap (sympy with a timeout); a generator failure marks the episode invalid
  (`custom.md:35`).
- Wrapper `wallfacer/train.py`: `import wallfacer.env` then `with_distributed_teardown(main)()` (`custom.md:58-66`).

### 4.4 Logging, checkpoints, collapse response
- W&B: `report_to: ["wandb"]`, `logging_steps: 1`, `log_phase_times: true`, `save_completions: true` (rollouts to
  parquet, `README.md:78`). Watch `reward/within_group_std`, `sampling/degenerate_group_frac`, `episode/turns`,
  `episode/tool_calls`, `episode/truncation_rate`, `entropy`, `sampling/logratio_mean`, and the slices
  (`monitoring.md:10-16,72-74,104-108`).
- Checkpoints: `save_steps: 10` to a mounted volume, `save_total_limit: 4`, plus copying the eval-best checkpoint
  aside (the recipe's advice, `gptoss...lora-ep1.yaml:172-173`); resume with `resume_from_checkpoint: true`.
- On collapse:
  - Echo trap or degenerate groups: resume from the last healthy checkpoint, raise difficulty variety (mix B levels),
    lower lr by 2x.
  - Turn collapse: raise `no_tool_use_penalty`, keep the cost penalty success-only.
  - Entropy blow-up: lower lr, keep `balance_token_mass: true`.
  - Never widen the IS bands (`gptoss...lora-ep1.yaml:137-138`).

### 4.5 Risks
- **Local SM120:** the RTX 5080 is not a Halo target; the images are SM90 and SM100/SM103
  (`agent-docs/infrastructure/docker.md:6-7`). Use it only for CPU tests and an upstream-vLLM Gate 0 for small models.
- **Modal two-image networking:** described above; budget day-2 time and do not block on it.
- **Version pins:** trainer and server must be the same release; the trainer refuses a vLLM older than 0.32.0 or an
  earlier release's image (`human-docs/rollout-servers.md:33-34`). Use `*-1.3.0` tags everywhere.
- **`whitehalo==1.3.0`:** Python 3.12+ on the host (`AGENTS.md:150`); inside Modal, install it in the image
  (`human-docs/modal.md:65`), and set `HALO_IN_CONTAINER=1` if it looks for Docker (`:45-49`).
- **Eval rerun:** the judges' image has no vLLM. Our eval must either self-serve slowly or take an endpoint
  (decision below).
- **gpt-oss on Hopper:** eager attention only. Book Blackwell.
- **Tool-parser mismatch:** a wrong parser turns calls into text, and the run raises after 2 rounds
  (`episodes.md:70`). Caught by S2/S3.
- **HF credit ceiling:** 150 credits = 15 h of 2xH200 or 27 h of 2x RTX PRO 6000; Brev carries the rest.

## Decisions needed
1. **RL platform:** HF Jobs plus Brev (documented) versus spending day-2 hours on a merged Modal image. The
   recommendation is HF and Brev for RL, Modal for everything else.
2. **`eval_command` server assumption:** self-contained transformers generation (slow) or `--base_url` to a
   judge-started vLLM. Ask the organizers.
3. **Nemotron 3.5 Lightning** cannot be RL-trained in Halo; drop it from Gate 0.
4. **gpt-oss on RTX PRO 6000** halves cost if SM120 works in the pinned images; test it in S2.
