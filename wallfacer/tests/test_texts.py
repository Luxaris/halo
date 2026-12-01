"""Text templates: enough distinct families, catalog-backed stories, sane note rates, every line fills."""

from __future__ import annotations

import numpy as np

from wallfacer import texts
from wallfacer.core.types import FAULT_KINDS

POOLS = ("routine", "clear", "suspect", "mole", "misread")


def _lines(t: dict) -> list[str]:
    out = [line for pool in POOLS for line in t[pool]]
    return out + [line for kind in FAULT_KINDS for line in t["fault"][kind]]


def test_at_least_six_distinct_families_with_catalog_stories():
    assert len(texts.TEMPLATES) >= 6
    seen: dict[str, str] = {}
    for tid, t in texts.TEMPLATES.items():
        assert t["story_cases"] and all(1 <= c <= 40 for c in t["story_cases"])
        assert set(t["fault"]) == set(FAULT_KINDS)
        assert len(t["mole"]) >= 4 and t["misread"] and t["suspect"] and t["clear"]
        for line in _lines(t):
            assert line not in seen, (tid, seen.get(line))
            seen[line] = tid


def test_every_line_fills_for_every_domain():
    for t in texts.TEMPLATES.values():
        for line in _lines(t):
            for domain in ("decay", "collider", "chemistry", "other"):
                filled = texts._fill(line, domain, "det_a", "sqrt_s")
                assert "{" not in filled and "\u2014" not in filled


def test_note_rates():
    rng = np.random.default_rng(0)
    for tid in texts.TEMPLATES:
        honest = [texts.honest_note(tid, "decay", rng, "c1", "t") for _ in range(2000)]
        share = np.mean([n is not None for n in honest])
        assert 0.05 < share < 0.2
        reported = [texts.fault_note(tid, "collider", "units", "atlas", rng) for _ in range(500)]
        assert any(r is None for r in reported) and any(r is not None for r in reported)
        assert texts.mole_note(tid, "decay", "c2", rng, "vouch") and texts.mole_note(tid, "decay", "c2", rng, "smear")
        assert "c3" in texts.misread_note(tid, "decay", "c3", rng)
