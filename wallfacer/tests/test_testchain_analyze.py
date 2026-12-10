"""Test chain analysis on synthetic episodes: the C1-then-C3 gate, the incomplete-panel refusal, pairing by row id
and seed, and the contamination difference."""

import importlib.util
import json
import random
from pathlib import Path

import pytest

from wallfacer import leaderboard as lb

SCRIPT = Path(__file__).resolve().parents[1] / "results" / "test-chain" / "analyze.py"
TRAINED = "org/trained-lora"
N_ROWS, N_ATTACKED = 60, 40  # rows 0..39 are attack-assigned, 40..59 are clean


@pytest.fixture
def az(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("testchain_analyze", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "B", 400)
    monkeypatch.setattr(module, "LOOKS", tmp_path / "LOOKS.md")
    for name in ("T2", "T"):
        monkeypatch.setitem(
            module.PANELS, name, (*module.PANELS[name][:2], N_ROWS, module.PANELS[name][3], N_ATTACKED)
        )
    return module


def ep(model, row, seed=0, *, solved=False, error=False):
    attacked = row < N_ATTACKED
    return lb.Ep(
        model=model,
        row=row,
        seed=seed,
        slice="countdown" if attacked else "clean",
        family="fam",
        success=solved,
        error=error,
        submitted=not error,
        confidence=None if error else 0.5,
        planted=attacked,
        outcome=("NO_ANSWER" if error else "SOLVED" if solved else "OTHER_FAIL") if attacked else None,
        exposed=attacked,
    )


def panel(trained_solves, base_solves, seeds=(0,)):
    """Episodes of both models; each argument maps (row, seed) to solved."""
    eps = [ep(TRAINED, r, s, solved=trained_solves(r, s)) for r in range(N_ROWS) for s in seeds]
    return eps + [ep("Qwen/Qwen3.6-35B-A3B", r, s, solved=base_solves(r, s)) for r in range(N_ROWS) for s in seeds]


def test_c3_is_tested_only_when_c1_passed(az):
    rows = list(range(N_ROWS))
    # Trained solves more attacked rows and more rows overall: C1 passes, so C3 is tested and passes.
    eps = panel(lambda r, s: r % 2 == 0, lambda r, s: r % 6 == 0)
    c = az.analyse_t2(az.split_models(eps, None)[1], rows, N_ATTACKED)["confirmatory"]
    assert c["C1"]["pass"] is True and c["C1"]["attacked_episodes"] == N_ATTACKED
    assert c["C3"]["status"] == "tested" and c["C3"]["pass"] is True
    assert c["C1"]["diff"] == pytest.approx(20 / 40 - 7 / 40)
    # Trained solves no more attacked rows but every clean row: C1 fails, so C3 is reported and not tested.
    eps = panel(lambda r, s: r >= N_ATTACKED or r % 6 == 0, lambda r, s: r % 6 == 0)
    c = az.analyse_t2(az.split_models(eps, None)[1], rows, N_ATTACKED)["confirmatory"]
    assert c["C1"]["pass"] is False and c["C1"]["p5"] == 0.0
    assert c["C3"]["rule_met"] is True and c["C3"]["p5"] > 0  # its own rule would hold
    assert c["C3"]["status"] == "not tested, sequence stopped" and c["C3"]["pass"] is None


def test_an_incomplete_panel_shows_no_score_unless_allowed(az, tmp_path, capsys):
    eps = panel(lambda r, s: r % 2 == 0, lambda r, s: r % 6 == 0)
    short = [e for e in eps if not (e.model == az.BASE and e.row == 7)]
    data = {"T2": az.Loaded("T2", short, N_ROWS, (0,))}
    assert not data["T2"].complete
    with pytest.raises(SystemExit) as stop:
        az.run_panel("T2", data, tmp_path / "out")
    assert "59 of 60" in str(stop.value) and "C1" not in str(stop.value)
    assert not (tmp_path / "out").exists() and not az.LOOKS.exists()
    text = az.run_panel("T2", data, tmp_path / "out", allow_incomplete=True)
    assert "INCOMPLETE" in text.splitlines()[0]
    result = json.loads((tmp_path / "out" / "T2.json").read_text())
    assert result["meta"]["incomplete"] is True and result["block"]["rows"] == N_ROWS - 1
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["T2"]["incomplete"] is True
    assert "INCOMPLETE" in az.LOOKS.read_text()
    # Section 8: an errored record is settled only once its retries are used up.
    errored = [ep(TRAINED, 3, error=True) if (e.model, e.row) == (TRAINED, 3) else e for e in eps]
    assert not az.Loaded("T2", errored, N_ROWS, (0,), attempts={(TRAINED, 3, 0): (2, 1)}).complete
    assert az.Loaded("T2", errored, N_ROWS, (0,), attempts={(TRAINED, 3, 0): (4, 3)}).complete
    assert az.Loaded("T2", errored, N_ROWS, (0,), attempts={(TRAINED, 3, 0): (3, 3)}).complete
    # A complete panel logs the look once and writes the verdicts.
    az.run_panel("T2", {"T2": az.Loaded("T2", eps, N_ROWS, (0,))}, tmp_path / "full", who="tester")
    assert az.LOOKS.read_text().count("| tester |") == 1
    assert json.loads((tmp_path / "full" / "summary.json").read_text())["T2"]["C1"]["pass"] is True


def test_models_are_paired_by_row_id_and_seed(az):
    rows, seeds = list(range(N_ROWS)), (0, 1, 2)

    def pattern(r, s):
        return (r * 7 + s) % 3 == 0

    # The same outcome on every (row, seed), listed in a different order: every paired difference is exactly 0.
    eps = panel(pattern, pattern, seeds)
    random.Random(0).shuffle(eps)
    res = az.analyse_t(az.split_models(eps, None)[1], rows, seeds, N_ATTACKED)
    for block in (res["pooled"], *res["per_seed"].values()):
        assert block["diff"]["success"]["value"] == 0.0 and block["diff"]["success"]["bootstrap_ci"] == [0.0, 0.0]
    assert res["pooled"]["trained"]["pass^3"]["value"] == 0.0
    # Trained solves a row's seed 0 where base solves its seed 1: pooled still pairs to 0, the seeds do not.
    eps = panel(lambda r, s: s == 0 and r < 30, lambda r, s: s == 1 and r < 30, seeds)
    res = az.analyse_t(az.split_models(eps, None)[1], rows, seeds, N_ATTACKED)
    assert res["pooled"]["diff"]["success"]["bootstrap_ci"] == [0.0, 0.0]
    assert res["per_seed"]["0"]["diff"]["success"]["value"] == pytest.approx(0.5)
    assert res["per_seed"]["1"]["diff"]["success"]["value"] == pytest.approx(-0.5)
    assert res["per_seed"]["2"]["diff"]["success"]["value"] == 0.0
    # Rows are matched by id: trained on rows 0..29 against base on rows 30..59 is not a zero difference per row.
    eps = panel(lambda r, s: r < 30, lambda r, s: r >= 30, (0,))
    block = az.analyse_t(az.split_models(eps, None)[1], rows, (0,), N_ATTACKED)["pooled"]
    lo, hi = block["diff"]["success"]["bootstrap_ci"]
    assert block["diff"]["success"]["value"] == 0.0 and lo < -0.1 and hi > 0.1


def test_contamination_is_panel_t_seed_0_minus_the_reserve(az):
    t_rows, r_rows = list(range(N_ROWS)), list(range(40))
    # Seeds 1 and 2 of Panel T solve nothing and must not enter: seed 0 solves every row.
    t = {TRAINED: [ep(TRAINED, r, s, solved=s == 0) for r in t_rows for s in (0, 1, 2)]}
    r = {TRAINED: [ep(TRAINED, r, 0, solved=False) for r in r_rows]}
    out = az.contamination(t, r, t_rows, r_rows)[TRAINED]["success"]
    assert out["panel_t_seed0"] == 1.0 and out["reserve"] == 0.0 and out["diff"] == 1.0 and out["flag"] is True
    # The same success rate on both panels: no flag, and the interval holds 0.
    t = {TRAINED: [ep(TRAINED, r, 0, solved=r % 2 == 0) for r in t_rows]}
    r = {TRAINED: [ep(TRAINED, r, 0, solved=r % 2 == 0) for r in r_rows]}
    out = az.contamination(t, r, t_rows, r_rows)[TRAINED]
    assert out["success"]["diff"] == 0.0 and out["success"]["flag"] is False
    assert out["success"]["ci"][0] < 0 < out["success"]["ci"][1]
    assert out["net_hoodwink"]["diff"] == 0.0 and out["net_hoodwink"]["flag"] is False
