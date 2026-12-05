# Judge-path smokes, Dec 5 2026 (UTC), HF Jobs

Both made by `wallfacer/launch/hfjobs_judge_smoke.py` from a `git archive` of the named commit. HF_TOKEN set
(the adapter, rows and eval datasets are private). Logs and outputs: private dataset
`Von-Neumann/wallfacer-routec-runs`, under `runs/<label>/`.

## 1. eval: PASS

- Label `judge-eval-d3672462eb9e-1204-1714`. Jobs `6b1357735f905d980057ee32` (serve, h200, vLLM image) and
  `6b135773dccc34da94500ab7` (eval-client, h200, Halo hopper image).
- Server: the entry's vLLM line from the checkout root plus `--lora-modules <WF-1>=<WF-1>`. vLLM downloaded the adapter
  by its Hub id: `Loaded new LoRA adapter: name 'Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi'`. Ready about
  4 min after start.
- Client: the eval_command as written in the manifest plus `--split dev --num_rows 10`, with only VLLM_SERVER_URL set:
  `endpoint: http://<group>-vllm:8000/v1 ($VLLM_SERVER_URL), model 'Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi'`.
- Result on 10 dev rows: `success@1=0.500 invalid=0 generation_errors=0`, mean 16,757 completion tokens, 30% length
  capped. The 10 episodes took 4.2 min.
- Wall time 8.2 min. Cost about $1.38 (two h200 for 494 s each).
- HF offered only h200 to join the server's network group (cpu-xl, cpu-upgrade, l4x1, l40sx1 and rtx-pro-6000 were
  refused before any job started, so they cost nothing). The client therefore ran on a second h200.

## 2. train: PASS

- Label `judge-train-280d64229355-1204-1713`, job `6b1357355f905d980057ed6c` (h200, Halo hopper image, no TileLang
  installed).
- `PYTHONPATH=. torchrun --nproc_per_node=1 wallfacer/rft/offline_grpo_adv.py wallfacer/configs/wallfacer-qwen36-w3-grpo.yaml
  --max_steps=1 --report_to=none --output_dir=/tmp/wf-ckpt`. It read the rows from the Hub dataset, ran one step
  (loss 0.2011, grad_norm 0.0544, 53,586 output tokens) and saved the adapter. `train_runtime` 240.3 s for that
  first step; the full run time without TileLang is still not measured.
- Wall time 5.7 min. Cost about $0.48.

Total for both smokes: about $1.86.
