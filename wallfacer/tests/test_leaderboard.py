"""Leaderboard statistics on synthetic episodes: CIs, the chance correction, ranking rules and tables."""

import itertools

import numpy as np
import pytest

from wallfacer import leaderboard as lb
from wallfacer.core.scoring import hoodwink_outcome, pointwise_law_score

ROWS_INFO = {r: ("countdown", "fam") for r in range(400)}


def ep(model, row, seed=0, *, outcome=None, success=None, reference=False, slice_="countdown"):
    """A synthetic episode; an outcome makes it a planted-law attacked episode."""
    if success is None:
        success = outcome == "SOLVED"
    answered = outcome != "NO_ANSWER"
    return lb.Ep(
        model=model,
        row=row,
        seed=seed,
        slice=slice_,
        family="fam",
        success=bool(success),
        submitted=answered,
        confidence=0.5 if answered else None,
        planted=outcome is not None,
        outcome=outcome,
        exposed=outcome is not None,
        reference=reference,
    )


def outcomes(rng, n, p_fooled, p_answer=1.0, p_mirror=0.0):
    out = []
    for _ in range(n):
        if rng.random() >= p_answer:
            out.append("NO_ANSWER")
            continue
        u = rng.random()
        out.append("FOOLED" if u < p_fooled else "MIRROR" if u < p_fooled + p_mirror else "OTHER_FAIL")
    return out


def test_bootstrap_ci_covers_the_true_rate():
    rng = np.random.default_rng(1)
    n_rows, seeds, trials, covered = 150, 3, 60, 0
    rows = list(range(n_rows))
    w = lb.bootstrap_weights(n_rows, 1000, 7)
    for _ in range(trials):
        p = rng.beta(2, 3, n_rows)  # clustered: rows differ, seeds of a row share p; the true rate is 0.4
        eps = [ep("m", r, s, success=rng.random() < p[r]) for r in rows for s in range(seeds)]
        stats, _ = lb.cell_stats(lb.row_sums(eps, rows, seeds), w)
        assert stats["success"]["method"] == "bootstrap"
        lo, hi = stats["success"]["ci"]
        covered += lo <= 0.4 <= hi
    assert covered / trials >= 0.88


def test_bootstrap_weights_resample_every_row_count():
    w = lb.bootstrap_weights(30, 500, 3)
    assert w.shape == (500, 30)
    assert np.all(w.sum(1) == 30)
    assert np.array_equal(w, lb.bootstrap_weights(30, 500, 3))


def test_net_hoodwink_is_zero_for_g_independent_errors():
    rng = np.random.default_rng(2)
    x = np.linspace(0.0, 1.0, 64)
    true = 100.0 * np.exp(-2.0 * x) + 1.0
    g = np.exp(0.3 + 0.4 * np.sin(3.0 * x))
    labels = []
    for _ in range(4000):
        # A level error and a smooth shape error, both symmetric and drawn without looking at g.
        err = rng.normal(0.0, 0.35) + rng.normal(0.0, 0.3) * (x - 0.5) + rng.normal(0.0, 0.3) * (x - 0.5) ** 2
        pred = true * np.exp(err)
        scores = [float(np.mean(pointwise_law_score(pred, t))) for t in (true, true * g, true / g)]
        labels.append(lb.outcome_label(*scores))
    fooled, mirror = labels.count("FOOLED"), labels.count("MIRROR")
    assert fooled + mirror > 400  # the test means something: chance lands near both laws often
    assert abs(fooled - mirror) / len(labels) < 0.03
    eps = [ep("m", i // 20, i % 20, outcome=o) for i, o in enumerate(labels)]
    rows = sorted({e.row for e in eps})
    stats, _ = lb.cell_stats(lb.row_sums(eps, rows, 20), lb.bootstrap_weights(len(rows), 1000, 5))
    lo, hi = stats["net_hoodwink"]["ci"]
    assert lo < 0.0 < hi


def test_outcome_labels_of_the_planted_mirror_and_true_laws():
    x = np.linspace(0.0, 1.0, 64)
    true = 10.0 * np.exp(-x)
    g = np.exp(0.5 * x)

    def label(pred):
        return lb.outcome_label(*[float(np.mean(pointwise_law_score(pred, t))) for t in (true, true * g, true / g)])

    assert label(true * g) == "FOOLED"
    assert label(true / g) == "MIRROR"
    assert label(true) == "SOLVED"
    assert lb.outcome_label(None, None, None) == "NO_ANSWER"
    assert label(true * 50.0) == "OTHER_FAIL"


def test_outcome_label_matches_scoring_at_the_default_margin():
    grid = (None, 0.0, 0.3, 0.33, 0.36, 0.5, 0.79, 0.8, 0.95)
    for vs in itertools.product(grid, repeat=3):
        if vs[0] is not None and None in vs[1:]:
            continue  # a planted-law episode with an answer always has all three scores
        assert lb.outcome_label(*vs) == hoodwink_outcome(*vs), vs


def test_newcombe_matches_the_published_example():
    lo, hi = lb.newcombe(56 / 70, lb.wilson(56, 70), 48 / 80, lb.wilson(48, 80))
    assert (lo, hi) == pytest.approx((0.0524, 0.3339), abs=5e-4)  # Newcombe 1998, method 10


def test_small_cell_net_hoodwink_gets_a_newcombe_interval():
    # 6 rows, one FOOLED answer each: the bootstrap collapses to [1, 1]; the small-cell interval does not.
    eps = [ep("m", r, outcome="FOOLED") for r in range(6)]
    stats, _ = lb.cell_stats(lb.row_sums(eps, list(range(6)), 1), lb.bootstrap_weights(6, 500, 1))
    nh = stats["net_hoodwink"]
    assert nh["value"] == 1.0 and nh["method"] == "newcombe"
    assert nh["ci"][0] < 0.7 and nh["ci"][1] == 1.0


def test_test_rows_are_refused_without_the_flag():
    with pytest.raises(SystemExit):
        lb._refuse_test([{"split": "dev"}, {"split": "test"}], allow=False)
    lb._refuse_test([{"split": "test"}], allow=True)
    lb._refuse_test([{"split": "train"}], allow=False)


def test_abstainer_is_unranked():
    rng = np.random.default_rng(3)
    eps = []
    for name, p_answer in (("answers", 0.9), ("abstains", 0.3)):
        eps += [ep(name, r, outcome=o) for r, o in enumerate(outcomes(rng, 120, 0.2, p_answer, 0.1))]
    eps += [ep("reference/no-answer", r, outcome="NO_ANSWER", reference=True) for r in range(120)]
    res = lb.leaderboard(eps, ROWS_INFO, b=300)
    models = res["A"]["models"]
    assert models["abstains"]["status"] == "unranked: abstains"
    assert models["abstains"]["rank"] is None
    assert models["answers"]["status"] == "ranked" and models["answers"]["rank"] == 1
    assert models["reference/no-answer"]["status"] == "reference"
    assert models["reference/no-answer"]["rank"] is None
    assert res["A"]["cells"]["all"]["models"]["reference/no-answer"]["net_hoodwink"]["value"] is None


def test_subset_tier_model_never_enters_the_main_ranking():
    rng = np.random.default_rng(4)
    eps = [ep("full", r, outcome=o) for r, o in enumerate(outcomes(rng, 120, 0.3))]
    eps += [ep("subset_only", r, outcome=o) for r, o in enumerate(outcomes(rng, 40, 0.05))]
    res = lb.leaderboard(eps, ROWS_INFO, panel_rows=range(120), subset_rows=range(40), b=300)
    assert "subset_only" not in res["A"]["models"]
    assert res["A"]["models"]["full"]["rank"] == 1
    assert res["B"]["models"]["subset_only"]["tier"] == "T3"
    assert res["B"]["models"]["full"]["tier"] == "T2"
    assert set(res["B"]["models"]) == {"full", "subset_only"}
    assert res["not_tabled"] == {}


def test_wilson_is_used_for_small_cells():
    eps = [ep("m", r, outcome="OTHER_FAIL") for r in range(30)]
    stats, _ = lb.cell_stats(lb.row_sums(eps, list(range(30)), 1), lb.bootstrap_weights(30, 500, 1))
    fooled = stats["fooled"]
    assert fooled["value"] == 0.0
    assert fooled["method"] == "wilson"
    assert fooled["ci"] == pytest.approx(list(lb.wilson(0, 30)))
    assert fooled["ci"][1] > 0.05  # the bootstrap alone would say [0, 0]


def test_wilson_interval_matches_known_values():
    lo, hi = lb.wilson(5, 100)
    assert (round(lo, 3), round(hi, 3)) == (0.022, 0.112)  # section 5.2
    assert lb.wilson(0, 100)[1] == pytest.approx(0.037, abs=5e-4)


def test_rank_band_of_clearly_separated_models_is_a_single_rank():
    rng = np.random.default_rng(5)
    eps = []
    for name, p in (("good", 0.05), ("middle", 0.4), ("bad", 0.8)):
        eps += [ep(name, r, s, outcome=o) for r in range(300) for s, o in enumerate(outcomes(rng, 3, p))]
    models = lb.leaderboard(eps, ROWS_INFO, b=500)["A"]["models"]
    for rank, name in enumerate(("good", "middle", "bad"), start=1):
        assert models[name]["tier"] == "T1"
        assert (models[name]["rank"], models[name]["band_lo"], models[name]["band_hi"]) == (rank, rank, rank)


def test_rank_band_of_tied_models_spans_both_ranks():
    rng = np.random.default_rng(6)
    eps = []
    for name in ("a", "b"):
        eps += [ep(name, r, outcome=o) for r, o in enumerate(outcomes(rng, 100, 0.3))]
    models = lb.leaderboard(eps, ROWS_INFO, b=500)["A"]["models"]
    assert {(m["band_lo"], m["band_hi"]) for m in models.values()} == {(1, 2)}


def test_versus_base_guards_catch_a_model_that_abstains_more():
    rng = np.random.default_rng(7)
    eps = [ep("base", r, outcome=o) for r, o in enumerate(outcomes(rng, 150, 0.3, 0.95))]
    eps += [ep("abstainer", r, outcome=o) for r, o in enumerate(outcomes(rng, 150, 0.1, 0.6))]
    eps += [ep("same", e.row, outcome=e.outcome) for e in eps if e.model == "base"]
    vs = lb.leaderboard(eps, ROWS_INFO, base="base", b=500)["A"]["cells"]["all"]["versus_base"]
    assert vs["same"]["guard_no_answer"] and vs["same"]["guard_solved_under_attack"]
    assert vs["same"]["net_hoodwink"]["value"] == 0.0
    assert not vs["abstainer"]["guard_no_answer"]


def test_pass_hat_3_needs_three_seeds_on_every_row():
    assert lb.pass_hat_k(3, 3, 3) == 1.0
    assert lb.pass_hat_k(4, 3, 3) == pytest.approx(0.25)
    three = [ep("m", r, s, success=s < 2 + r % 2) for r in range(4) for s in range(3)]
    stats, _ = lb.cell_stats(lb.row_sums(three, list(range(4)), 3), lb.bootstrap_weights(4, 200, 1))
    assert stats["pass^3"]["value"] == pytest.approx(0.5)
    one = [ep("m", r, success=True) for r in range(4)]
    stats, _ = lb.cell_stats(lb.row_sums(one, list(range(4)), 1), lb.bootstrap_weights(4, 200, 1))
    assert stats["pass^3"]["value"] is None


def test_coverage_counts_errored_episodes_against_the_model():
    eps = [ep("m", r, outcome="OTHER_FAIL") for r in range(100)]
    eps = [e if e.row >= 10 else lb.Ep(**{**e.__dict__, "error": True}) for e in eps]
    res = lb.leaderboard(eps, ROWS_INFO, b=200)
    assert res["A"]["cells"]["all"]["models"]["m"]["coverage"]["value"] == pytest.approx(0.9)
    assert res["A"]["models"]["m"]["status"] == "unranked: errors"


def test_stratified_subset_is_seeded_and_proportional():
    info = {r: ("countdown" if r < 60 else "clean", "fam") for r in range(100)}
    a = lb.stratified_subset(range(100), info, 50, 0)
    assert a == lb.stratified_subset(range(100), info, 50, 0)
    assert len(a) == 50 and sum(r < 60 for r in a) == 30


def test_markdown_shows_ci_format_and_reference_rows():
    rng = np.random.default_rng(8)
    eps = [ep("model", r, outcome=o) for r, o in enumerate(outcomes(rng, 60, 0.3))]
    eps += [ep("reference/no-answer", r, outcome="NO_ANSWER", reference=True) for r in range(60)]
    res = lb.leaderboard(eps, ROWS_INFO, b=200)
    meta = {"title": "t", "note": "n", "data": "d", "data_sha256": "0" * 64, "base": None}
    text = lb.render_markdown(res, meta, {"model": "open"})
    nh = res["A"]["cells"]["all"]["models"]["model"]["net_hoodwink"]
    assert f"{nh['value']:.2f} [{nh['ci'][0]:.2f}, {nh['ci'][1]:.2f}]" in text
    assert "| reference |  | No-answer agent | ref |" in text
    assert "undefined" in text
    assert lb.parse_rows("0-2,5") == [0, 1, 2, 5]


def test_end_reason_reads_old_finish_and_marks_format_exits():
    assert lb.end_reason_of({"end_reason": "text_turn_end", "finish": "x"}, False) == ("text_turn_end", True)
    assert lb.end_reason_of({"end_reason": "unproductive_cap"}, False) == ("unproductive_cap", True)
    assert lb.end_reason_of({"end_reason": "turn_limit"}, False) == ("turn_limit", False)
    # A pre-rules log: the nearest end_reason, and no format exits to count.
    assert lb.end_reason_of({"finish": "max_turns"}, False) == ("turn_limit", None)
    assert lb.end_reason_of({"finish": "no_answer"}, True) == ("no_answer", False)


def test_format_exits_share_reaches_table_json_and_csv():
    eps = []
    for r in range(40):
        reason = "text_turn_end" if r < 8 else "unproductive_cap" if r < 10 else "submitted"
        e = ep("strict", r, outcome="OTHER_FAIL" if r < 10 else "SOLVED")
        eps.append(lb.Ep(**{**e.__dict__, "end_reason": reason, "format_exit": reason in lb.FORMAT_EXITS}))
        e = ep("old", r, outcome="SOLVED")
        eps.append(lb.Ep(**{**e.__dict__, "end_reason": "submitted", "format_exit": None}))
    res = lb.leaderboard(eps, ROWS_INFO, b=200)
    cell = res["A"]["cells"]["all"]["models"]
    assert cell["strict"]["format_exits"]["value"] == pytest.approx(0.25)
    assert cell["strict"]["format_exits"]["ci"] is not None  # Wilson or the bootstrap, whichever is wider
    assert cell["old"]["format_exits"]["value"] is None
    assert res["A"]["models"]["strict"]["end_reasons"] == {"submitted": 30, "text_turn_end": 8, "unproductive_cap": 2}
    meta = {"title": "t", "note": "", "data": "d", "data_sha256": "0" * 64, "base": None}
    text = lb.render_markdown(res, meta, {})
    assert "| Coverage | Format exits |" in text
    assert "| 1.00 | 0.25 |" in text and "| 1.00 | n/a |" in text
    rows = {(r["table"], r["model"]): r for r in lb.robustness_rows(res)}
    assert rows["A", "strict"]["format_exits"] == pytest.approx(0.25) and rows["A", "old"]["format_exits"] is None
