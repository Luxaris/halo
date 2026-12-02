# GRPO routes for Wallfacer on Halo (written Dec 2, 2026)

Question: is there a worked example of GRPO with Halo that fits our case (Qwen3.6-35B-A3B, LoRA, a multi-turn
tool environment), and what is the lowest-risk way to run it on the credits we may get (Modal $200, Brev $100)?

## 1. Tutorials and worked examples that exist

No third-party tutorial, blog post, video or participant writeup on Halo GRPO turned up: web search, GitHub issues
(created after Nov 20), and the forks that show up in search. The only fork found is
[aimlapi/halo-aimlapi](https://github.com/aimlapi/halo-aimlapi), an unmodified copy of the docs. Everything that
exists is first-party:

| What | Where | Covers our case? |
|---|---|---|
| Async GRPO with environments (multi-turn, tools) | [docs](https://whitecircle.com/halo/docs/training-methods/async-grpo-environments), local `agent-docs/training-methods/async-grpo/setup.md` | Yes, the method. Bare-metal or compose only |
| Qwen3.6-35B-A3B env-GRPO recipes, LoRA at ep1 | `examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-code-contests-lora-ep1.yaml` (4 trainer GPUs plus 2 servers) | Model yes; our config is derived from it |
| Online GRPO in an HF Jobs network group (two jobs) | `human-docs/huggingface-jobs.md:297-341`, [docs](https://whitecircle.com/halo/docs/huggingface-jobs) | Two-container pattern, Qwen3-4B single-turn |
| Rollout server via compose | `human-docs/rollout-servers.md:16-38`, `docker-compose.vllm.yml` | Yes, the Brev route |
| Modal page | upstream `competition` `human-docs/modal.md:~302-306` (not in our merge base) | **Says no Modal recipe exists for online or env GRPO**: "Run them on your own machine" or on HF Jobs |
| White Circle cookbook (online GRPO, measured runs) | `human-docs/cookbooks/halo-whitecircle-cookbook.md`, Notion "White Circle" page | Single-turn online GRPO only. Env and offline are documented as supported but have no measured run |
| Offline GRPO | [docs](https://whitecircle.com/halo/docs/training-methods/offline-grpo), `agent-docs/training-methods/grpo/offline.md` | Single-message completions only (see Route C) |
| Modal's own GRPO examples ([TRL](https://modal.com/docs/examples/grpo_trl), [verl](https://modal.com/docs/examples/grpo_verl)) and Modal Dojo | modal.com | Not Halo; they colocate vLLM in TRL/verl, which Halo has no mode for |

Competition Notion guide (read through the Notion API): the Modal page says only "sandboxes via
`--halo-rollout-backend modal`" and "`gpu="H100:8"`, 8 is the maximum". The Getting-started page says
`whitehalo setup --with-vllm` "for online or environmental GRPO". `whitehalo` pulls the server image but does not
start the server (`whitehalo.md`: only `probe-server`). The NVIDIA/Brev page is "under construction till
Thursday". None of these pages has a GRPO walkthrough.

## 2. Facts that hold across routes

- **No colocated mode.** "The server must own GPUs that no trainer rank uses" (`human-docs/rollout-servers.md:11-14`,
  `agent-docs/training-methods/async-grpo/setup.md:3-9`). The trainer and vLLM images have incompatible
  torch/transformers stacks (`Dockerfile:1-2`). The weight-sync rendezvous is IPv4 only
  (`agent-docs/infrastructure/rollout-servers.md:77-79`).
- **Minimum GPUs for Qwen3.6-35B-A3B LoRA env-GRPO: 2 x H200** (1 server, 1 trainer at ep1, LoRA r64 on attention).
  2 x H100 80 GB does not fit: 67 GB of bf16 weights leaves vLLM almost no KV cache (`wallfacer/launch/brev/README.md`).
  Offline GRPO, SFT and DPO: **1 x H200** (the floor's SFT ran there).
- **Modal prices (modal.com/pricing, read today):** H100 $0.001192/s = **$4.29/h**, H200 $0.001386/s = **$4.99/h**,
  B200 $7.49/h, plus CPU and RAM (we measured $5.31/h for H200 plus a 4-CPU container). The Notion guide's
  "$3.95 H100" is out of date. Brev: price depends on the cloud behind it. Public H200 listings are about
  $3.8-5.0 per GPU-hour, so a 2 x H200 VM is **about $8-10/h [UNVERIFIED until the console opens Dec 4]**.
- **fla/triton on Hopper.** Upstream fixed it on Dec 2 (`b88c7fa6`, PR #309): a torch fallback for
  `chunk_bwd_dqkwg`, registered at model load (`halo/kernels/gated_delta_backward.py`). It is plain Python and runs
  in the 1.3.0 images, but it is **not in our branch** (merge base `2ffbfc15`). Upstream also notes that Modal and HF
  jobs run the image's `/workspace` Halo, not your checkout (`modal.md:~132` upstream). Our Modal SFT works around
  this with `pip_install("tilelang==0.1.16")` (`wallfacer/launch/modal_sft.py:132-135`).
  **The env-GRPO kits do not**: `wallfacer/launch/job_train.sh` and `brev/compose.yml` install no tilelang, so
  Routes A and B would die at the first backward exactly as the floor did. Fix before any GPU spend: install tilelang
  in `job_train.sh`, or merge `halo/competition` and overlay `halo/kernels/` too.
- **MoE.** Qwen3.5/3.6 MoE: vLLM online GRPO ran at ep2, and LoRA at ep1 on both engines
  (`human-docs/supported-matrix.md:112`). Keep `moe_balancing: none` (bias_update would split trainer and vLLM
  routing) and serve with `--moe-backend triton`.
- **Tool masking.** Env-GRPO trains one row per assistant turn on sampled tokens. Tool outputs are never trained
  (`async-grpo/performance.md:64`, and `online-sdpg.md:13` says it explicitly).

## 3. Routes

### Route A: online env-GRPO, two containers on one Brev VM (docker compose)

- **Official?** Yes. Compose is the documented layout: `setup.md:41-59`, `rollout-servers.md:16-38`, and
  `docker-compose.vllm.yml` (server on GPU 7, trainer on GPUs 0-6 by default).
- **GPUs and cost:** 2 x H200. About $8-10/h [UNVERIFIED]. The $100 covers a 90-min smoke plus about 8 h of main run,
  about 50 steps of 64 episodes (ENDGAME 8.1).
- **Blockers:** tilelang is missing from the kit (above). Brev credit arrives Dec 4, and VM availability is unknown.
  `rollout_group_port` must be free on the host. The 2 x H100 fallback means switching to Qwen3.5-9B.
- **Recipe** (the kit exists: `wallfacer/launch/brev/README.md`):
  1. Add `pip install tilelang==0.1.16` to `job_train.sh` before `torchrun`, commit, then
     `wallfacer/launch/hf_jobs.sh stage --go`.
  2. On the VM: `export HF_TOKEN=... WANDB_API_KEY=...`, then `bash setup.sh <rev>` (pulls `halo:hopper-1.3.0` and
     `halo:vllm-0.32.0-1.3.0`).
  3. Server: `VLLM_MODEL=Qwen/Qwen3.6-35B-A3B VLLM_CUDA_DEVICES=1 VLLM_TOOL_PARSER=qwen3_xml
     VLLM_REASONING_PARSER=qwen3 VLLM_CHAT_TEMPLATE=qwen3/qwen3.6-reasoning-effort.jinja HALO_SCRATCH=...`, plus
     `--moe-backend triton --enable-prefix-caching` through `VLLM_EXTRA_ARGS`. Check `curl :8000/health`.
  4. Trainer: `CUDA_VISIBLE_DEVICES=0 DIST_NCCL_TIMEOUT_MINUTES=60 torchrun --nproc_per_node=1 wallfacer/train.py
     wallfacer/configs/wallfacer-qwen36-35b-a3b.yaml`. Key settings: `environment_type: wallfacer`, `max_turns: 12`,
     `use_peft: true`, `lora_r: 64`, `expert_parallel_size: 1`, `rollout_server_url: http://localhost:8000`,
     `rollout_group_port: 51216`, `num_generations: 8`, `gradient_accumulation_steps: 64`,
     `rollout_max_episode_tokens: 24000`, `use_chunked_grpo_logprobs: true`, `beta: 0.0`, `loss_type: dapo`,
     `moe_balancing: none`, `learning_rate: 2e-6`. `run.sh smoke ... --go` (90-min cap), then `run.sh main`.
- **Risk: MEDIUM.** It is the documented layout and our kit is written, but it has never run on a GPU: no Phase 1b
  smoke yet.

### Route B: online env-GRPO in one Modal container (2 GPUs), merged image

- **Official?** **No.** Upstream `modal.md:301-307`: "this page has no Modal recipe for one". Every Modal-native way
  around it is closed:
  - [Sandbox Sidecars](https://modal.com/docs/guide/sandbox-sidecars) are CPU-only on GPU sandboxes.
  - [VM sandboxes](https://modal.com/docs/guide/vm-sandboxes) (the Docker-in-sandbox runtime) cannot have GPUs:
    "GPU Sandboxes are only supported with `runtime="gvisor"`".
  - `@modal.experimental.clustered` networks over i6pn, which is IPv6, and Halo refuses IPv6.

  That leaves one container with two Python environments.
- **GPUs and cost:** `gpu="H200:2"` = $9.98/h plus CPU, about $10.5/h. $200 buys about 18 h.
- **Recipe (our own engineering):**
  1. A Modal image from `halo:hopper-1.3.0`, plus `tilelang==0.1.16`.
  2. A separate venv, `/opt/vllm`, holding `vllm==0.32.0`. Replay `Dockerfile.vllm:38-118` against it:
     `patch_vllm_source.py`, the `/opt/vllm_patches` sitecustomize set (it includes `vllm_image_identity_patch.py`,
     which the trainer's preflight requires: `engine_preflight.py:186-203`), the `/opt/nccl_compat` pickle shim, the
     NCCL pin from `uv.lock`, and `VLLM_ENFORCE_STRICT_TOOL_CALLING=0`. Then run `docker/vllm/parity/check.py`.
  3. In the function: start `CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat
     VLLM_SERVER_DEV_MODE=1 /opt/vllm/bin/vllm serve ...` with the same flags as Route A, wait for `/health`, then run
     the Route A trainer on GPU 0. Loopback keeps the IPv4 sync happy.
- **Blockers:** whether the PyPI vLLM wheel matches the CUDA 13 runtime the image pins; whether the identity and
  parity checks pass outside the official build; 45 GB image builds and cold starts; tilelang.
- **Risk: HIGH.** Probably 0.5-1 day of image work before the first step. It is also the only route that earns
  "Best use of Modal" for the GRPO run itself.

### Route C: offline GRPO, one image, on completions sampled on Modal

- **Official?** Yes: `scripts/training/grpo/offline.py` and `examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml`.
  PEFT attention LoRA is admitted and tested (`supported-matrix.md:178`, `tests/gpu/trainers/lora/test_lora_offline_grpo*`).
- **The ENDGAME 8.5/8.6 objection still holds for whole episodes.** I checked it against the current code and
  upstream:
  - every completion token is trained (`halo/trainers/grpo/offline/group_rows.py:17-74`: no role mask, and the file
    is unchanged upstream);
  - a group is one row with a single shared prompt (`offline.md:14,26`).

  So a multi-turn completion would train on tool outputs, and per-turn rows give singleton groups.
- **What does work: branch at the decision turn.** Take an episode's history up to its final `submit` turn and use
  it as the `prompt` (a message list with tool calls and tool outputs, plus a `tools` column). Sample K fresh final
  turns from that one prefix. Each completion is then a single assistant message, so nothing from a tool is trained.
  Score each with `wallfacer/core/scoring.score`, which is deterministic and needs no rollout. This is the decision
  where hoodwinking happens: which law to submit, which readings to flag, what confidence to give.
  - Closest prior work: Tree-GRPO ([arXiv 2509.21240](https://arxiv.org/abs/2509.21240), ICLR 2026) and VinePPO,
    which branch from shared prefixes inside online RL.
  - Halo has no branching feature. What is ours is the offline, decision-turn-only form.
  - Limit: it teaches the final judgement, not how to experiment.
- **GPUs and cost:** sampling on 1 H200 with the vLLM image (the `modal_eval.py` path). About 300 prefixes x K=6 x
  about 3k tokens = 5.4M generated tokens at about 2k tok/s = about 0.75 h, about $5 including the $0.59 load.
  Training on 1 H200: about 120 non-degenerate groups x 4-6 rows x about 23k tokens, roughly 11-16M tokens at about
  5M tok/h, so 2-3 h, about $12-16 [INFERENCE from the floor's 2.6M tokens in 0.3-0.6 h]. **About $20-25 per round;
  2-3 rounds fit in $200.**
- **Recipe:**
  1. Prefixes from Stage A and floor episodes that ended in `submit` (attacked rows first). Rebuild the messages
     with `reasoning_content` kept: issue #314 means the saved trajectories drop it.
  2. A sampler script on Modal: vLLM chat with `n=K`, `temperature=1.0`, no seed (issue #315), the same parser
     and template flags as eval.
  3. Rows: `{prompt, completions:[[assistant msg]], rewards, tools}`.
  4. Config: `model_name_or_path` (base, or the floor merged); `chat_template`: the Qwen3.6 effort jinja;
     `force_chat_template: true`; `attn_implementation: flash_attention_2`; `expert_parallel_size: 1`;
     `use_peft: true`; `lora_r: 64`; `lora_alpha: 128`; `lora_target_modules: [q_proj,k_proj,v_proj,o_proj]`;
     `tools_field: tools`; `advantage_method: quantile_norm`; `drop_degenerate_groups: true`; `loss_type: dapo`;
     `kl_beta: 0.0`; `max_prompt_length: null`; `max_completion_length: 4096`; `use_chunked_grpo_logprobs: true`;
     `moe_balancing: none`; `per_device_train_batch_size: 1`; `gradient_accumulation_steps: 32`; `num_train_epochs: 1`;
     `learning_rate: 1e-5` [INFERENCE: LoRA, above the 5e-6 full-FT recipe].
  5. `torchrun --nproc_per_node=1 scripts/training/grpo/offline.py <cfg>` in the `modal_sft.py` image (it already
     carries tilelang).
  6. Merge, re-sample from the new policy, and repeat. This is iterated offline GRPO, so it is on-policy at the
     start of each round.
- **Blockers:** whether `render_prompt_completions` keeps the final turn's `<think>` block (it renders with
  `interleaved_thinking=False`, `scripts/training/grpo/offline.py:41-53`); a 20k-token prompt is forwarded once
  per completion, with no shared-prefix packing; NO_ANSWER episodes have no submit turn to branch from.
- **Risk: LOW-MEDIUM.** It is the floor's proven stack (one image, 1 H200, tilelang) with a different trainer
  script.

### Route D: other single-container RL in Halo

- **DPO or KTO on the same branched pairs** (best vs worst final turn). DPO is supported and runs in one container
  on 1 H200. KTO refuses `tools_field` (`preference/kto.md:13`). DPO accepts it on text rows (`dpo.md:98` refuses it
  only in vision mode) [INFERENCE]. Risk LOW, but it is preference optimization, not GRPO.
- **More RFT rounds (SFT on filtered successes).** This is the floor, already done once. Risk LOW.
- **Online GRPO (RLVR) and online SDPG** need a vLLM server too (`online-sdpg.md:3`) and are single-turn: no gain
  over Route A.
- **Halo "sandbox on Modal"** (`--halo-rollout-backend modal`, `agent-docs/reference/configuration-reference.md`) moves only *code execution*
  to Modal. It does not move the GPUs, so it does not make Route A or B single-container. Our env does not need it
  (its `python` tool runs locally). It would only be a "Best use of Modal" checkbox.

## 4. White Circle as a reward, per route

| Route | Documented | Notes |
|---|---|---|
| A, B (env-GRPO) | Yes. `grpo/rewards/whitecircle.md:6` ("environmental GRPO"); Notion White Circle page (`view: full` for agents) | No measured env run in the cookbook. Tool calls (our `submit`) are judged only after open PR [#311](https://github.com/whitecircle/halo/pull/311), or with our explicit selectors. The 5 checks/s project cap means 64 episodes x 1 call should be fine per step, but a 3-term setup is not. `verify_backend()` probes the term at launch (`setup.md:33-35`) |
| C (offline) | Yes. `halo run score-offline-grpo` (`whitecircle.md:139-145`, Notion) | Fits the branched rows directly: one call per completion, about 1.8k calls per round |
| D (DPO/RFT) | No reward term | WC can still filter or pick pairs offline |

## 5. Recommendation

- **If the $200 Modal credit arrives:**
  1. **Route C first.** It is a real Halo GRPO run on the decision turn: $20-25 a round, the floor's proven image,
     no NCCL. Round 1 starts from the floor or base. Readout on dev hoodwink and solved-under-attack.
  2. Spend at most $25 on a Route B image spike in parallel. Only if it reaches one full step, use $100-120 for an
     env-GRPO run on Modal.
- **If only Brev ($100) arrives:** **Route A** with the existing kit, after the tilelang fix: 90-min smoke, then the
  8-h main run. Route C needs only 1 GPU, so it can also run on a 1 x H200 Brev VM if A fails in the smoke.
- **Biggest unknown:** whether our env-GRPO loop (the wallfacer env, the Qwen3.6 LoRA ep1 trainer, the vLLM NCCL
  sync, `--moe-backend triton`, the tilelang backward) completes even one optimizer step. Nothing in the env-GRPO
  path has run on a GPU yet; the floor exercised only SFT and eval.
- **Cheapest test that resolves it:** the Route A smoke with `max_steps: 2`, `num_generations: 4`,
  `gradient_accumulation_steps: 8` and `max_turns: 4` on any 2-GPU Hopper box: about 30-40 min including the 400 s
  model loads, about **$6** on Modal-equivalent rates. Before that, at $0, run `tests/cpu/grpo` plus
  `wallfacer/tests`, and render one branched Route C row on CPU to check that the `<think>` block and the token
  ids survive.
