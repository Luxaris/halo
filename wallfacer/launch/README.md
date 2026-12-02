# Launch kit: Phases 1b, 4 and 5

Every script here is a dry run unless given `--go`: it prints the exact commands and spends nothing.

| File | What it does |
|---|---|
| `hf_jobs.sh {stage,probe,smoke,main,cancel-all}` | HF Jobs network group: h200 vLLM server + h200 trainer (`human-docs/huggingface-jobs.md`, "Online GRPO in a network group") |
| `job_train.sh` | trainer entrypoint inside the hopper image, on HF Jobs and on Brev: installs tilelang 0.1.16 (`--no-deps`, so the image's NCCL stays), builds the dataset, waits for the server, trains, cancels the HF server job on exit |
| `prepare_data.py` | train.jsonl + dev.jsonl (sha256-checked) to the `save_to_disk` dir `/wfdata/wallfacer-env` the configs name |
| `brev/` | the same two-container layout on one 2x H200 Brev VM, through Halo's `docker-compose.vllm.yml` (`brev/README.md`) |
| `modal_eval.py` | Phase 5: vLLM on 1 Modal H200 (base, or base + LoRA) and `wallfacer/eval.py` on the frozen test set for N seeds |
| `modal_sft.py` | RFT Stage B LoRA SFT on 1 Modal H200; with `--trainer offline-grpo` the Route C offline GRPO round on `modal_branch_sample.py`'s rows |
| `modal_branch_sample.py` | Route C: K final turns per Stage A decision-turn prefix (`wallfacer/rft/branch.py`; `--last-turn` adds turn-limit and output-budget exits) on 1 Modal H200, scored into offline GRPO rows |

## How code and data reach a job

- **Dataset.** Halo reads a local `.jsonl` as a single split and a local directory only as a `save_to_disk`
  dataset (`halo/data/sources/loading.py`, `load_dataset_from_source`); a bare `org/name` is a Hub id and `s3://` is
  S3. There is no `hf://buckets/...` source. So both Qwen3.6 configs now name `/wfdata/wallfacer-env`, which
  `prepare_data.py` writes in the job from the staged `train.jsonl` ("train") and `dev.jsonl` ("test", the
  in-training eval). Each file is checked against `wallfacer/data/SHA256SUMS` from the staged code first.
  `test.jsonl` never goes to a training job.
- **Code.** `hf_jobs.sh stage --go` writes, for the current HEAD `<rev>`, into `~/.cache/wallfacer/stage/<rev>/`:
  `code.tar` (`git archive` of `wallfacer/` and the Qwen3.6 chat template), `repo.tar` (the whole tree, for Brev),
  `data/{train,dev}.jsonl` and `jinja/qwen3.6-reasoning-effort.jinja`, then runs the one upload:

  ```bash
  hf buckets sync ~/.cache/wallfacer/stage/<rev> hf://buckets/Brownian/wallfacer-runs/stage/<rev>
  ```

  It refuses to stage while `wallfacer/launch`, the configs or `wallfacer/data` have uncommitted changes, and the
  sha256 check fails if `~/.cache/wallfacer/data` is not the frozen build HEAD records.
- **In the job.** The trainer mounts the bucket read-write at `/outputs`, unpacks `code.tar` over the image's
  `/workspace` (Halo itself stays the image's 1.3.0 build), and writes checkpoints to `/outputs/runs/<run>`, so
  they survive the job. The server mounts the bucket read-only at `/bucket` for the chat template.
- **Secrets.** `HF_TOKEN` (from `hf auth login`) and `WANDB_API_KEY` (export it in the shell) go in by name through
  `--secrets`; nothing is written to a file. W&B: entity `${WANDB_ENTITY}`, project `wallfacer`, run name = job run id.

## Prerequisites (once)

```bash
pip install -U "huggingface_hub>=2.5"   # the installed hf 1.30.0 has no --network-group; 2.5.0 has it
hf auth login                           # token with job.write
export WANDB_API_KEY=...                # shell only
```

Org-billed credits: `export WF_NAMESPACE=<org>` (adds `--namespace`). The bucket is `WF_BUCKET`
(default `Brownian/wallfacer-runs`).

## Costs and hard limits

| Run | GPUs | Rate | Hard limit | Cap |
|---|---|---|---|---|
| HF probe (`cpu-basic`) | 0 | | 5 min | $0.0002 |
| HF smoke (Phase 1b) | h200 + h200 | $5/h each | `--timeout 90m` on each job | $15 |
| HF main (Phase 4 EP1) | h200 + h200 | $5/h each | `--timeout 540m` on each job | $90 |
| Brev smoke / main | 2x H200 VM | about $10/h [UNVERIFIED] | 90 min / 480 min (`timeout`) | $15 / $80 |
| Modal Phase 5, per model | 1 H200 + 4-CPU eval container | $4.99 + $0.316 = $5.31/h | `--max-usd / $5.31` h | `--max-usd` (default $25) |

HF timeouts are `cap x 60 / ($5 x 2)` minutes; `WF_CAP_USD` overrides the cap. The trainer cancels the server job
when it exits for any reason, so a run that ends early stops billing both GPUs; the server job's own `--timeout`
is the backstop.

## Launch sequences by branch of ENDGAME-PLAN.md section 8.2

### 1. HF coupon arrives (the main line)

```bash
wallfacer/launch/hf_jobs.sh probe --go            # $0.0002; "ok" in the log, or a 403 meaning no Pro (branch 1b)
wallfacer/launch/hf_jobs.sh stage --go            # free; after the data freeze is committed
wallfacer/launch/hf_jobs.sh smoke --go            # Phase 1b, $15 cap, about 70 min
hf jobs ps --label project=wallfacer              # ids; then: hf jobs logs -f <trainer-id>
python wallfacer/watch.py --wandb ${WANDB_ENTITY}/wallfacer/<wandb-run-id> --hf-job <server-id> --hf-job <trainer-id>
```

Check the Phase 1b success criteria in W&B (step 1 done and a weight sync, `within_group_std` above 0.05, peak
memory under 90%, cost per step), then:

```bash
wallfacer/launch/hf_jobs.sh main --go             # Phase 4 EP1, $90 cap, 9 h limit
```

Total HF: $15 + $90 = $105 of 150, leaving $45 (Phase 4b needs $30; Phase 5 on HF needs about $20).
Stop everything at once with `wallfacer/launch/hf_jobs.sh cancel-all --go`.

If the smoke OOMs on one trainer H200, the plan's EP2 fallback (trainer on `h200x2`, $22.50 smoke, 7.5 h main) needs
an EP2 config (`expert_parallel_size: 2`, `--nproc_per_node=2`) that does not exist yet; it is not scripted here.

### 1b. The probe returns 403 (Jobs need Pro)

Nothing else on HF; ask the organizers, and go to branch 2.

[REMOVED: private]

```bash
wallfacer/launch/hf_jobs.sh stage --go            # the bucket is the hand-off to the VM; free
```

Then `brev/README.md`: create a 2x H200 VM, `setup.sh <rev>`, `run.sh smoke <rev> <scratch> --go` (90 min, about
$15), `WF_SHUTDOWN=1 run.sh main <rev> <scratch> --go` (480 min, about $80), `brev stop <name>`. Total about $95
plus setup time at the VM rate, against the $100 credit [UNVERIFIED Brev price].

### 3. HF and Brev both unusable by Dec 6, 12:00 CET: Pipeline B on Modal

Pipeline B (rollouts, success filter, LoRA SFT in the hopper image) is not in this kit. Phase 5 then runs from the
same $30 only if $8 or more is left:

```bash
~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py --model base --seeds 1 --max-usd 8
```

### 4. Nothing by Dec 7, 12:00 CET

No training. The base row only, on Modal:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py \
    --model base --max-usd 12 --go
```

### Phase 5 (after branch 1 or 2): base and trained, 3 seeds each

```bash
# best checkpoint chosen on dev only; download it (free)
hf buckets sync hf://buckets/Brownian/wallfacer-runs/runs/<run>/checkpoint-<N> ~/.cache/wallfacer/adapters/<run>-<N>
M="MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py"
eval "$M --model base --max-usd 12"                                                      # dry run: plan + sha check
eval "$M --model base --max-usd 12 --go"
eval "$M --model lora --adapter-dir ~/.cache/wallfacer/adapters/<run>-<N> --max-usd 12 --go"
```

$12 per model gives a 2.26 h hard limit; both models stay inside the plan's $25 Modal cap. Records land in
`wallfacer/results/phase5/<model>-<split>-<rev>-<time>/`: per seed the eval_env report (`seed<k>.json`), the
trajectories (`seed<k>.trajectories.jsonl`) and the eval log, the vLLM log tail, and `metrics.json` (model load
seconds, generation tok/s from vLLM's `/metrics`, wall seconds per episode, GPU seconds and $). The plan's 1440 gate0
leaderboard episodes are a separate run against a served model and are not in this script.

Throughput smoke first (base model, first 10 dev rows, one seed, $2 hard cap; `--smoke` refuses the test split):

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/share/uv/tools/modal/bin/python wallfacer/launch/modal_eval.py \
    --smoke --limit 10 --go
```

## Not verified (needs spending or a GPU)

- Any job actually starting: the HF commands were checked with `hf jobs run --dry-run` (huggingface_hub 2.5.0),
  which resolves every flag, the network group, alias, labels, secrets and bucket volumes without submitting. The
  Modal script was run without `--go` (snapshot, sha check, image definitions, timeout); its images were not built.
- That a bucket mounts with its `stage/<rev>` subpaths readable and checkpoints written through `/outputs` at
  training speed; that `${HF_NETWORK_GROUP_PREFIX}vllm` resolves to an IPv4 address (Halo's weight sync refuses
  IPv6-only names, `agent-docs/infrastructure/rollout-servers.md`); that port 51216 is free in the trainer job.
- That `HfApi().cancel_job` exists in the hopper-1.3.0 image's huggingface_hub (if not, `job_train.sh` prints the
  manual `hf jobs cancel` and the server's `--timeout` still holds).
- vLLM 0.32 serving the attention-only LoRA on the MoE model (`--enable-lora --max-lora-rank 64`); the plan's
  fallback is a merged checkpoint.
- Modal: `modal.forward` tunnel throughput for 32 concurrent episodes, and the H200 rate at the time of the run.
- Brev: price, VM image (docker compose, NVIDIA runtime), `/ephemeral` disk, and whether a powered-off VM bills.
