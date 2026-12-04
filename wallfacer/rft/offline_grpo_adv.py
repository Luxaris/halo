"""Halo 1.3.0's offline GRPO (scripts/training/grpo/offline.py) with per-completion advantages given in the rows.

    torchrun --nproc_per_node=1 wallfacer/rft/offline_grpo_adv.py CONFIG.yaml [--key=value ...]   (cwd: Halo's repo)

The judges' Halo is whitehalo==1.3.0, unmodified, so the change lives here and is applied at runtime: Halo's
`tokenize_offline_grpo_rows` (halo/trainers/grpo/offline/group_rows.py, looked up as a module global by
`tokenize_offline_splits`) is replaced by `tokenize_rows`, then Halo's script runs as `__main__`, unchanged.

A row with an `advantages` list (wallfacer/rft/episode_rows.py) is tokenized by Halo's own function and its
computed advantages are replaced by the given ones, one per completion in order; its `group_size` column (the K of
the episode group) replaces len(completions), so the dapo normalizer weighs the turn 1/K. With
drop_degenerate_groups a row whose given advantages are all 0 is dropped, as Halo drops a group with one reward. A
row whose `advantages` is null (or a dataset without the column) goes through Halo's function untouched.
"""

from __future__ import annotations

import math
import os
import runpy
import sys
from typing import Any

from halo.trainers.grpo.offline import group_rows

HALO_TOKENIZE = group_rows.tokenize_offline_grpo_rows
HALO_SCRIPT = "scripts/training/grpo/offline.py"
HALO_INPUTS = ("prompt", "completions", "rewards")


def _given(advantages: Any, group_size: Any, n: int) -> tuple[list[float], int]:
    if len(advantages) != n:
        raise ValueError(f"a row has {len(advantages)} advantages for {n} completions")
    values = [float(a) for a in advantages]
    if not all(math.isfinite(a) for a in values):
        raise ValueError(f"a row has a non-finite advantage: {values}")
    size = n if group_size is None else int(group_size)
    if size < 1:
        raise ValueError(f"group_size {group_size} is not positive")
    return values, size


def tokenize_rows(batch: dict[str, list[Any]], indices: list[int], **knobs: Any) -> dict[str, list[Any]]:
    """`tokenize_offline_grpo_rows` with the rows' own advantages where they carry them (module docstring)."""
    given = batch.get("advantages")
    if given is None or all(a is None for a in given):
        return HALO_TOKENIZE(batch, indices, **knobs)
    sizes = batch.get("group_size") or [None] * len(indices)
    out: dict[str, list[Any]] | None = None
    for i, idx in enumerate(indices):
        one = {key: [batch[key][i]] for key in HALO_INPUTS}
        if given[i] is None:
            part = HALO_TOKENIZE(one, [idx], **knobs)
        else:
            advantages, size = _given(given[i], sizes[i], len(batch["completions"][i]))
            if knobs.get("drop_degenerate_groups") and not any(advantages):
                continue
            part = HALO_TOKENIZE(one, [idx], **{**knobs, "drop_degenerate_groups": False})
            if len(part["advantage"]) != len(advantages):
                raise ValueError(
                    f"row {idx}: Halo made {len(part['advantage'])} rows of {len(advantages)} completions"
                )
            part["advantage"] = advantages
            part["group_size"] = [size] * len(advantages)
        if out is None:
            out = {key: [] for key in part}
        for key, values in part.items():
            out[key].extend(values)
    if out is None:  # every row dropped: Halo's empty batch, same columns
        empty = {key: [] for key in HALO_INPUTS}
        return HALO_TOKENIZE(empty, [], **knobs)
    return out


def install() -> None:
    """Point Halo's group_rows at `tokenize_rows`, imported by module name so datasets workers pickle a reference."""
    from wallfacer.rft import offline_grpo_adv  # noqa: PLC0415 - the importable copy, not __main__

    group_rows.tokenize_offline_grpo_rows = offline_grpo_adv.tokenize_rows


def main() -> None:
    install()
    script = os.environ.get("HALO_OFFLINE_GRPO_SCRIPT", HALO_SCRIPT)
    sys.argv = [script, *sys.argv[1:]]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
