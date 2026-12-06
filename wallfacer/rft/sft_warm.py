"""Halo's SFT (scripts/training/sft.py) with the LoRA warm-started from $WALLFACER_INIT_ADAPTER: the trainer's
freshly wrapped PEFT model gets the saved adapter's weights (offline_grpo_adv.load_init_adapter, exact key and shape
match) when training begins. modal_sft.py runs this for `--trainer sft --init-adapter DIR`; the CLI is sft.py's."""

from __future__ import annotations

import os
import runpy
import sys
from typing import Any

HALO_SFT_SCRIPT = "scripts/training/sft.py"


def install(adapter_dir: str) -> None:
    import transformers  # noqa: PLC0415 - container side

    from wallfacer.rft import offline_grpo_adv  # noqa: PLC0415

    train = transformers.Trainer.train

    def train_warm(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, "_wallfacer_warm", False):
            offline_grpo_adv.load_init_adapter(self.model, adapter_dir)
            self._wallfacer_warm = True
        return train(self, *args, **kwargs)

    transformers.Trainer.train = train_warm


def main() -> None:
    adapter_dir = os.environ.get("WALLFACER_INIT_ADAPTER")
    if not adapter_dir:
        raise SystemExit("sft_warm needs $WALLFACER_INIT_ADAPTER")
    install(adapter_dir)
    sys.argv = [HALO_SFT_SCRIPT, *sys.argv[1:]]
    runpy.run_path(HALO_SFT_SCRIPT, run_name="__main__")


if __name__ == "__main__":
    main()
