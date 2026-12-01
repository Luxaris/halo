"""Domain simulators. Each module defines one class implementing wallfacer.core.types.Lab."""

from __future__ import annotations

import importlib

_LABS = {
    "decay": ("wallfacer.labs.decay", "DecayLab"),
    "collider": ("wallfacer.labs.collider", "ColliderLab"),
}


def get_lab(domain: str):
    """Return a Lab instance for a domain name."""
    module, cls = _LABS[domain]
    return getattr(importlib.import_module(module), cls)()


def domains() -> tuple[str, ...]:
    return tuple(_LABS)
