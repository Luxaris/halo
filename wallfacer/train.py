"""Halo env-GRPO launch wrapper: registers environment_type "wallfacer", then runs the stock trainer.

    torchrun --nproc_per_node=1 wallfacer/train.py wallfacer/configs/wallfacer-gptoss20b.yaml

Ray actors unpickle the registered factory as an import of wallfacer.env, so the repo root must be on PYTHONPATH on
every node (it is, when launched from the repo root inside the Halo image).

Two opt-in hooks, both off unless their environment variable is set (wallfacer/launch/hfjobs_grpo.py sets them):
- WF_INIT_ADAPTER=<dir>: warm start. The trainer's fresh LoRA (B = 0) takes the saved adapter's tensors at train
  begin, ahead of Halo's first weight push (both are train-begin callbacks; transformers' defaults run first), so the
  run starts from that adapter, e.g. the SFT floor. r, alpha and the targets must match the config's; every saved
  tensor must land on a trainer parameter of the same shape. A resumed run (a LoRA B already nonzero: a fresh
  adapter's B is exactly 0) keeps its checkpoint.
- WF_METRICS_JSONL=<path>: rank 0 appends every log line (TRL's train and eval_ metrics) as JSON with the step, the
  wall time and the CUDA peak reserved memory as a share of the device, for the job's watcher and smoke gate.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import wallfacer.env  # noqa: F401  registers "wallfacer"

WARM_START_ENV = "WF_INIT_ADAPTER"
METRICS_ENV = "WF_METRICS_JSONL"
_LORA = re.compile(r"\.lora_(A|B)(\.[^.]+)?\.weight$")
_WRAPPERS = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod.", "module.")


def lora_key(name: str) -> str | None:
    """A LoRA weight's name with the wrappers, the adapter name and the multimodal nesting taken out, so a saved
    adapter's keys (base_model.model.model.language_model.layers.N...lora_A.weight) and a live PEFT model's
    parameters (base_model.model.model.layers.N...lora_A.default.weight, FSDP prefixes) meet; None for others."""
    m = _LORA.search(name)
    if m is None:
        return None
    stem = name[: m.start()]
    for w in _WRAPPERS:
        stem = stem.replace(w, "")
    stem = stem.removeprefix("base_model.model.").replace("model.language_model.", "model.")
    return f"{stem}.lora_{m.group(1)}.weight"


def _peft_config(model):  # noqa: ANN001, ANN202 - the PeftModel's active LoraConfig
    for module in model.modules():
        config = getattr(module, "peft_config", None)
        if isinstance(config, dict) and config:
            return next(iter(config.values()))
    raise RuntimeError(f"{WARM_START_ENV} is set but the model holds no PEFT adapter (use_peft: true?)")


def warm_start(model, adapter_dir: Path) -> dict[str, int]:  # noqa: ANN001 - the trainer's (PEFT) model
    """Copy the saved adapter's LoRA tensors into the model's LoRA parameters in place; returns the counts."""
    import torch  # noqa: PLC0415 - trainer side
    from safetensors.torch import load_file  # noqa: PLC0415
    from torch.distributed.tensor import DTensor, distribute_tensor  # noqa: PLC0415

    saved_config = json.loads((adapter_dir / "adapter_config.json").read_text())
    live = _peft_config(model)
    want = (saved_config["r"], saved_config["lora_alpha"], sorted(saved_config["target_modules"]))
    got = (live.r, live.lora_alpha, sorted(live.target_modules))
    if want != got:
        raise RuntimeError(f"adapter {adapter_dir} has (r, alpha, targets) {want}; the trainer's LoRA has {got}")
    saved = {}
    for name, tensor in load_file(str(adapter_dir / "adapter_model.safetensors")).items():
        key = lora_key(name)
        if key is None or key in saved:
            raise RuntimeError(f"adapter tensor {name!r} is not a LoRA weight or maps twice ({key})")
        saved[key] = tensor
    lora = [(name, param, lora_key(name)) for name, param in model.named_parameters() if lora_key(name) is not None]
    with torch.no_grad():
        restored = any(
            bool((p.full_tensor() if isinstance(p, DTensor) else p).abs().sum() > 0)
            for _, p, key in lora
            if key.endswith(".lora_B.weight")
        )
    if restored:
        print("[wf warm start] skipped: the trainer's LoRA B is nonzero (a resumed checkpoint)")  # noqa: T201
        return {"skipped": 1}
    landed, fresh = set(), []
    with torch.no_grad():
        for name, param in model.named_parameters():
            key = lora_key(name)
            if key is None:
                continue
            if key not in saved:
                fresh.append(name)
                continue
            src = saved[key]
            if param.device.type == "meta":
                raise RuntimeError(f"{name} is still on the meta device at train begin")
            if tuple(param.shape) != tuple(src.shape):
                raise RuntimeError(f"{name}: trainer shape {tuple(param.shape)}, adapter {tuple(src.shape)}")
            src = src.to(dtype=param.dtype)
            if isinstance(param, DTensor):
                param.copy_(distribute_tensor(src.to(param.device), param.device_mesh, param.placements))
                full = param.full_tensor()
            else:
                param.copy_(src.to(param.device))
                full = param
            if not torch.equal(full.cpu(), src.cpu()):
                raise RuntimeError(f"{name} does not hold the adapter's tensor after the copy")
            landed.add(key)
    missing = sorted(set(saved) - landed)
    if missing:
        raise RuntimeError(f"{len(missing)} adapter tensors found no trainer parameter, e.g. {missing[:4]}")
    if fresh:
        print(f"[wf warm start] {len(fresh)} trainer LoRA weights not in the adapter stay fresh, e.g. {fresh[:4]}")  # noqa: T201
    print(f"[wf warm start] {len(landed)} LoRA tensors from {adapter_dir}")  # noqa: T201
    return {"landed": len(landed), "fresh": len(fresh)}


def _callbacks() -> list:
    from transformers import TrainerCallback  # noqa: PLC0415 - trainer side

    state = {"warm": None}

    class WarmStart(TrainerCallback):
        def on_train_begin(self, args, state_, control, model=None, **kwargs):  # noqa: ANN001, ANN201, ARG002
            state["warm"] = warm_start(model, Path(os.environ[WARM_START_ENV]))

    class MetricsJsonl(TrainerCallback):
        def __init__(self, path: Path):
            self.path = path

        def on_log(self, args, state_, control, logs=None, **kwargs):  # noqa: ANN001, ANN201, ARG002
            if os.environ.get(WARM_START_ENV) and state["warm"] is None:
                raise RuntimeError(f"{WARM_START_ENV} is set but the warm start never ran before the first log")
            if not state_.is_world_process_zero:
                return
            import torch  # noqa: PLC0415

            row = {"step": state_.global_step, "time": time.time(), **(logs or {})}
            if torch.cuda.is_available():
                total = torch.cuda.get_device_properties(0).total_memory
                row["cuda_peak_frac"] = torch.cuda.max_memory_reserved(0) / total
            if state["warm"] is not None:
                row["warm_start"] = state["warm"]
            with self.path.open("a") as f:
                f.write(json.dumps(row, default=float) + "\n")

    out: list = []
    if os.environ.get(WARM_START_ENV):
        out.append(WarmStart())
    if os.environ.get(METRICS_ENV):
        out.append(MetricsJsonl(Path(os.environ[METRICS_ENV])))
    return out


def install_callbacks() -> None:
    """Prepend the opt-in callbacks to transformers' defaults, which every Trainer instantiates first."""
    from transformers import trainer  # noqa: PLC0415

    trainer.DEFAULT_CALLBACKS[:0] = _callbacks()


if __name__ == "__main__":
    from halo.entrypoints.script import with_distributed_teardown
    from scripts.training.grpo.environmental import main

    install_callbacks()
    with_distributed_teardown(main)()
