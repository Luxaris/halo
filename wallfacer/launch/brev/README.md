# Wallfacer on a Brev VM

The fallback for the HF Jobs network group (ENDGAME-PLAN.md section 8.2, step 2): one VM, two containers, Halo's
own `docker-compose.vllm.yml` with `compose.yml` here layered on top. vLLM serves Qwen3.6-35B-A3B on GPU 1, the
trainer runs on GPU 0, and the weight sync stays on 127.0.0.1 (host network), so the IPv4-only sync is not an issue.

## VM

- **2x H200** (141 GB each). A 2x H100 80GB VM does not fit this model: the bf16 weights alone are about 67 GB, which
  leaves the vLLM GPU almost no KV cache at `--gpu-memory-utilization 0.85` and the trainer no room for activations.
  On H100s use the Qwen3.5-9B config instead (ENDGAME-PLAN.md section 8.1), which needs its own serve line.
- About 200 GB of disk for the weights (about 70 GB, pulled once into `<scratch>/hf`), the two images and checkpoints.
- Docker with the NVIDIA runtime and `docker compose` v2; Brev's GPU images ship both [UNVERIFIED until the VM is up].

## Steps

On this box, once (free):

```bash
wallfacer/launch/hf_jobs.sh stage --go      # repo.tar + train/dev jsonl -> hf://buckets/Brownian/wallfacer-runs/stage/<rev>
```

Copy `setup.sh` to the VM (`brev refresh` adds the VM to `~/.ssh/config` under its name):

```bash
scp wallfacer/launch/brev/setup.sh <name>:
```

On the VM (`brev shell <name>`), with the two keys exported in the shell only, never written to a file. The paths
below assume the default scratch dir `/ephemeral/wallfacer`; `setup.sh` prints the right one if it fell back to
`~/wallfacer-scratch`.

```bash
export HF_TOKEN=... WANDB_API_KEY=...
bash setup.sh <rev>                                            # pulls the stage, extracts the repo, pulls both images
bash /ephemeral/wallfacer/repo/wallfacer/launch/brev/run.sh smoke <rev> /ephemeral/wallfacer        # dry run
bash /ephemeral/wallfacer/repo/wallfacer/launch/brev/run.sh smoke <rev> /ephemeral/wallfacer --go   # 90 min cap
WF_SHUTDOWN=1 bash /ephemeral/wallfacer/repo/wallfacer/launch/brev/run.sh main <rev> /ephemeral/wallfacer --go
```

Run the long one inside `tmux` so a dropped SSH session does not kill it. `run.sh` kills the stack at the limit
(smoke 90 min, main 480 min) and always runs `docker compose down`.

## Auto-shutdown

`WF_SHUTDOWN=1` makes `run.sh` power the VM off when the run ends or hits its limit. Whether a powered-off Brev VM
stops billing depends on the provider behind it [UNVERIFIED]; the safe stop is from the laptop:

```bash
brev stop <name>      # stops compute billing; the disk survives
brev delete <name>    # after the checkpoints are copied off
```

Copy the checkpoints off before deleting: `hf buckets sync /ephemeral/wallfacer/runs/<run>
hf://buckets/Brownian/wallfacer-runs/runs/<run>`.
