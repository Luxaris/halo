"""Halo env-GRPO launch wrapper: registers environment_type "wallfacer", then runs the stock trainer.

    torchrun --nproc_per_node=1 wallfacer/train.py wallfacer/configs/wallfacer-gptoss20b.yaml

Ray actors unpickle the registered factory as an import of wallfacer.env, so the repo root must be on PYTHONPATH on
every node (it is, when launched from the repo root inside the Halo image).
"""

import wallfacer.env  # noqa: F401  registers "wallfacer"
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
