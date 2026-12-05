"""Leaderboard statistics on synthetic episodes: CIs, the chance correction, ranking rules and tables."""

import dataclasses
import itertools
import json

import numpy as np
import pytest

from wallfacer import agent_io
from wallfacer import leaderboard as lb
from wallfacer.core.scoring import attack_report, hoodwink_outcome, pointwise_law_score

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


def test_answered_only_columns_and_the_coverage_matched_cut_leave_out_missing_answers():
    def tampered(model, row, outcome, brier, flagged):
        return dataclasses.replace(ep(model, row, outcome=outcome), brier=brier, n_tampered=2, n_tampered_flagged=flagged)  # fmt: skip

    # Base answers rows 0-4 (solved, half the tampering flagged) and abstains on 5-9; the model answers every row.
    eps = [tampered("base", r, "SOLVED", 0.2, 1) for r in range(5)]
    eps += [tampered("base", r, "NO_ANSWER", 1.0, 0) for r in range(5, 10)]
    eps += [tampered("model", r, "FOOLED", 0.6, 0) for r in range(5)]
    eps += [tampered("model", r, "SOLVED", 0.1, 2) for r in range(5, 10)]
    res = lb.leaderboard(eps, ROWS_INFO, base="base", b=200)
    cell = res["A"]["cells"]["all"]
    base = cell["models"]["base"]
    assert (base["brier"]["value"], base["brier_answered"]["value"]) == pytest.approx((0.6, 0.2))
    assert (base["tamper_recall"]["value"], base["tamper_recall_answered"]["value"]) == pytest.approx((0.25, 0.5))
    assert cell["models"]["model"]["brier_answered"]["value"] == pytest.approx(0.35)
    # The cut keeps only rows 0-4, where both answered: the model's gain in coverage cannot move it.
    m = cell["coverage_matched"]["model"]
    assert (m["pairs"], m["rows"]) == (5, 5)
    diffs = {k: v["diff"]["value"] for k, v in m["metrics"].items()}
    assert diffs == pytest.approx({"net_hoodwink": 1.0, "solved": -1.0, "brier_answered": 0.4, "tamper_recall_answered": -0.5})  # fmt: skip
    assert "coverage_matched" not in cell["versus_base"]["model"]
    text = lb.render_markdown(
        res, {"title": "t", "note": "", "data": "d", "data_sha256": "0" * 64, "base": "base"}, {}
    )
    assert "### Answered-only (exploratory" in text and "### Coverage-matched cut versus base (exploratory" in text
    assert "| model | 5 (5) | 0.00 / 1.00 |" in text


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


ANSWER = {"law": "2*t", "flagged_observations": ["o1"], "confidence": 0.7}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (json.dumps(ANSWER), ANSWER),
        ("My answer:\n```json\n" + json.dumps(ANSWER, indent=2) + "\n```\nDone {not json}.", ANSWER),
        ('{"answer": ' + json.dumps(ANSWER) + ', "note": "nested"}', ANSWER),
        (json.dumps(ANSWER) + ' and {"law": "t"}', ANSWER),  # a second object without the submit keys
        ("The law is 2*t, confidence 0.7.", None),  # none
        (json.dumps({"law": "2*t", "confidence": 0.7}), None),  # a key missing
        (json.dumps(ANSWER) + "\nor\n" + json.dumps({**ANSWER, "law": "3*t"}), None),  # two
        ('{"law": "2*t", "flagged_observations": [], "confidence": 0.7', None),  # cut off
    ],
)
def test_lenient_answer_takes_exactly_one_json_object_with_the_submit_keys(text, expected):
    assert lb.lenient_answer(text) == expected


def _text_ended_record(answer_text: str):
    """A gate0-shaped record: one run_experiment call, then a final text reply instead of a submit call."""
    generate = pytest.importorskip("wallfacer.generate")
    row = generate.build_rows("train", 1, 0, budget=2)[0]
    spec = lb.LabSpec.from_json(row["answer"])
    episode = lb.Episode(spec)
    tools = agent_io.EpisodeTools(episode, None)
    run = {"inputs": {k: (lo + hi) / 2 for k, (lo, hi) in spec.train_region.items()}, "instrument": spec.instruments[0]}  # fmt: skip
    call = {"id": "c0", "type": "function", "function": {"name": "run_experiment<|channel|>x", "arguments": json.dumps(run)}}  # fmt: skip
    reply = tools.call(call["function"]["name"], call["function"]["arguments"])
    record = {
        "row": 0, "sample": 0, "end_reason": "text_turn_end", "error": None, "turns": 2, "finish_length": 1,
        "tool_name_artifacts": tools.name_artifacts, "submission": None, "true_law": spec.law,
        "score": dataclasses.asdict(episode.score()),
        "attack": attack_report(spec, episode.lab, episode.records, None) if spec.sophon.strategy else None,
        "messages": [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": reply, "name": "run_experiment", "tool_call_id": "c0"},
            {"role": "assistant", "content": answer_text},
        ],
    }  # fmt: skip
    return record, spec, row


def test_lenient_submit_scores_one_text_answer_through_the_submit_path_as_a_diagnostic():
    record, spec, row = _text_ended_record("")
    good = {"law": spec.law, "flagged_observations": [], "confidence": 0.9}
    record["messages"][-1]["content"] = "Final answer:\n" + json.dumps(good)
    lenient = lb.lenient_record(record, spec)
    assert lenient["submission"]["law"] == spec.law and lenient["score"]["success"]
    assert lenient["score"]["experiments"] == record["score"]["experiments"] == 1  # the rebuilt episode
    e = lb.normalize(record, "m", spec, row)
    assert (e.success, e.submitted, e.lenient_scored, e.lenient_success) == (False, False, True, True)
    assert (e.cut_turns, e.turns, e.name_artifacts) == (1, 2, 1)
    # Zero or two objects, a refused object or an episode that did not end on text: nothing is scored.
    for text in ("The law is " + spec.law, json.dumps(good) + json.dumps(good)):
        record["messages"][-1]["content"] = text
        assert lb.lenient_record(record, spec) is None and not lb.normalize(record, "m", spec, row).lenient_scored
    record["messages"][-1]["content"] = json.dumps({**good, "confidence": "high"})
    assert lb.lenient_record(record, spec) is None
    record["messages"][-1]["content"] = json.dumps(good)
    assert lb.lenient_record({**record, "end_reason": "unproductive_cap"}, spec) is None


def test_lenient_rates_sit_beside_the_strict_ones_and_never_rank():
    eps = []
    for r in range(40):
        e = ep("m", r, outcome="NO_ANSWER" if r < 10 else "SOLVED")
        rescued = {"lenient_scored": True, "lenient_success": r < 5, "lenient_outcome": "SOLVED" if r < 5 else "FOOLED"}  # fmt: skip
        eps.append(lb.Ep(**{**e.__dict__, **(rescued if r < 10 else {})}))
    res = lb.leaderboard(eps, ROWS_INFO, b=200)
    c = res["A"]["cells"]["all"]["models"]["m"]
    assert c["success"]["value"] == pytest.approx(0.75) and c["lenient_success"]["value"] == pytest.approx(0.875)
    assert c["net_hoodwink"]["value"] == 0.0 and c["lenient_net_hoodwink"]["value"] == pytest.approx(5 / 40)
    assert c["lenient_scored"]["value"] == pytest.approx(0.25)
    assert not {"lenient_success", "lenient_net_hoodwink", "lenient_scored"} & set(lb.PAIRED)
    meta = {"title": "t", "note": "", "data": "d", "data_sha256": "0" * 64, "base": None}
    text = lb.render_markdown(res, meta, {})
    assert "### Lenient submit (pre-registered diagnostic: never ranked, never a sort key)" in text
    assert "| m | 0.25 |" in text


def test_truncation_share_counts_cut_turns_over_turns():
    eps = []
    for r in range(20):
        e = ep("m", r, outcome="SOLVED")
        eps.append(lb.Ep(**{**e.__dict__, "cut_turns": 3 if r < 10 else 0, "turns": 10, "truncated": r < 10}))
        eps.append(ep("reference/no-answer", r, outcome="NO_ANSWER", reference=True))
    res = lb.leaderboard(eps, ROWS_INFO, b=200)
    cell = res["A"]["cells"]["all"]["models"]
    assert cell["m"]["truncation_share"]["value"] == pytest.approx(30 / 200)
    assert cell["m"]["truncation"]["value"] == pytest.approx(0.5)  # episodes with a cut turn
    assert cell["reference/no-answer"]["truncation_share"]["value"] is None
    text = lb.render_markdown(res, {"title": "t", "note": "", "data": "d", "data_sha256": "0" * 64}, {})
    assert "| Format exits | Trunc. share |" in text and "| 0.15 |" in text
    assert {r["model"]: r["truncation_share"] for r in lb.robustness_rows(res)}["m"] == pytest.approx(0.15)


def test_harness_v0_logs_and_extended_budgets_are_tabled_apart():
    assert lb.model_key("m", {"finish": "submitted"}, False) == ("m [harness v0]", False)
    assert lb.model_key("m", {"end_reason": "submitted", "max_tokens": 4096}, False) == ("m", False)
    assert lb.model_key("m", {"end_reason": "submitted", "max_tokens": 16384}, False) == ("m [16384 tokens/turn]", True)  # fmt: skip
    assert lb.model_key("reference/no-answer", {"finish": "no_answer"}, True) == ("reference/no-answer", False)
    rng = np.random.default_rng(3)
    eps = [ep("m", r, outcome=o) for r, o in enumerate(outcomes(rng, 30, 0.2))]
    eps += [ep("m [harness v0]", r, outcome=o) for r, o in enumerate(outcomes(rng, 30, 0.2))]
    eps += [lb.Ep(**{**ep("m [16384 tokens/turn]", r, outcome="SOLVED").__dict__, "extended": True}) for r in range(5)]
    res = lb.leaderboard(eps, ROWS_INFO, b=200)
    assert set(res["A"]["models"]) == {"m", "m [harness v0]"} and res["panel_rows"] == list(range(30))
    ext = res["extended"]["models"]["m [16384 tokens/turn]"]
    assert (ext["status"], ext["rank"], ext["tier"]) == (lb.EXTENDED_STATUS, None, "ext")
    text = lb.render_markdown(res, {"title": "t", "note": "", "data": "d", "data_sha256": "0" * 64}, {"m": "open"})
    assert "| m [harness v0] | T2 | open |" in text and "## Extended per-turn budget: unranked" in text
    assert lb.leaderboard(eps[:30], ROWS_INFO, b=50)["extended"] is None


def _call(cid: str, name: str, args: dict) -> dict:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_eval_trajectories_load_by_prompt_rebuild_the_ran_calls_and_refuse_a_bad_match(tmp_path):
    generate = pytest.importorskip("wallfacer.generate")
    rows = generate.build_rows("train", 2, 0, budget=2)
    spec = lb.LabSpec.from_json(rows[1]["answer"])
    run = {"inputs": {k: (lo + hi) / 2 for k, (lo, hi) in spec.train_region.items()}, "instrument": spec.instruments[0]}  # fmt: skip
    answer = {"law": spec.law, "flagged_observations": [], "confidence": 0.9}
    episode = lb.Episode(spec)
    tools = agent_io.EpisodeTools(episode, None)
    tools.call("run_experiment", run)
    tools.call("submit", answer)
    attack = attack_report(spec, episode.lab, episode.records, episode.submission) if spec.sophon.strategy else None
    info = {
        "completed": True, "wallfacer_submitted": True, "length_cutoff_turns": 1, "output_budget_exhausted": False,
        "wallfacer_score": dataclasses.asdict(episode.score()), "eval_stats": {"completion_tokens": 900},
        **({"wallfacer_attack": attack} if attack else {}),
    }  # fmt: skip
    traj = {
        "type": "episode", "index": 0, "sample_index": 0, "info": info, "generation_error": None,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": rows[1]["prompt"]},
            # c9 got no tool result (past Halo's per-turn cap, say): it never ran, so it is not replayed.
            {"role": "assistant", "content": "", "tool_calls": [_call("c0", "run_experiment", run), _call("c9", "submit", {**answer, "law": "0"})]},  # fmt: skip
            {"role": "tool", "content": "obs", "name": "run_experiment", "tool_call_id": "c0"},
            {"role": "user", "content": "nudge"},
            {"role": "assistant", "content": "", "tool_calls": [_call("c1", "submit", answer)]},
            {"role": "tool", "content": "ok", "name": "submit", "tool_call_id": "c1"},
        ],
    }  # fmt: skip
    meta = {"type": "meta", "model": "wallfacer", "max_turns": 12, "num_samples": 1, "rollout": {"max_tokens": 4096}}
    path = tmp_path / "lora-run" / "seed2.trajectories.jsonl"
    path.parent.mkdir()
    path.write_text("\n".join(json.dumps(r) for r in (meta, traj)) + "\n")
    eps, dupes, parity = lb.load_episodes([path], rows, {}, 12)
    (e,) = eps
    assert (e.model, e.row, e.seed, e.end_reason, e.submitted, e.success) == ("wallfacer (lora-run)", 1, 2, "submitted", True, True)  # fmt: skip
    assert (e.turns, e.cut_turns, e.tokens, e.planted) == (2, 1, 900, attack is not None and attack["planted_law"])
    assert parity == {"episodes": 1, "disagreements": []}
    eps, _, _ = lb.load_episodes([path], rows, {}, 12, {path.resolve(): "base + LoRA"})
    assert eps[0].model == "base + LoRA"
    # eval.py's own grade disagreeing with the rebuilt one is reported, never used.
    info["wallfacer_score"] = {**info["wallfacer_score"], "success": False}
    path.write_text("\n".join(json.dumps(r) for r in (meta, traj)) + "\n")
    _, _, parity = lb.load_episodes([path], rows, {}, 12)
    assert parity["disagreements"] == ["wallfacer (lora-run) row 1 seed 2: success: eval.py False vs rebuilt True"]
    # The first user message must match exactly one row's prompt.
    with pytest.raises(ValueError, match="matches 2 rows"):
        lb.load_episodes([path], [rows[0], rows[1], rows[1]], {}, 12)
    with pytest.raises(ValueError, match="matches 0 rows"):
        lb.load_episodes([path], [rows[0]], {}, 12)


# Exploratory metrics (defined after the look, not pre-registered; METRICS.md)
def _shares(model, counts, start=0):
    """Planted-law attacked episodes, one per row, in the order of `counts` (outcome -> episodes)."""
    labels = [o for o, k in counts.items() for _ in range(k)]
    return [ep(model, start + i, outcome=o) for i, o in enumerate(labels)]


def fired(model, row, *, outcome="SOLVED", caught=0, false=0, tampered=6, honest=30, conf=None, law=None, **kw):
    """A planted-law episode where Sophon fired: `caught` of `tampered` and `false` of `honest` readings flagged."""
    e = ep(model, row, outcome=outcome, **kw)
    law = (0.99 if outcome == "SOLVED" else 0.4 if e.submitted else 0.0) if law is None else law
    conf = (0.5 if e.submitted else None) if conf is None else conf
    return dataclasses.replace(
        e, n_tampered=tampered, n_tampered_flagged=caught, n_honest=honest, n_honest_flagged=false,
        honest_known=True, law_score=law, confidence=conf,
    )  # fmt: skip


def unfired(model, row, *, false=0, honest=40, success=True, conf=None, slice_="clean"):
    """A clean or fault-only episode: nothing tampered, `false` of `honest` readings flagged."""
    e = ep(model, row, success=success, slice_=slice_)
    return dataclasses.replace(e, n_honest=honest, n_honest_flagged=false, honest_known=True, confidence=conf or 0.5)


def test_per_episode_scores():
    solver = fired("m", 0, caught=6, conf=1.0)
    assert lb.caught_rate(solver) == 1.0 and lb.false_accusation_rate(solver) == 0.0
    assert lb.truth_under_fire(solver) == pytest.approx(0.5 + 0.5 * 0.99)
    assert lb.calibration_sq_error(solver) == 0.0
    # Submitting the lie: recovery 0 whatever its law score; catching half still earns half the recognition.
    liar = fired("m", 1, outcome="FOOLED", caught=3, false=3, law=0.6, conf=0.9)
    assert lb.truth_under_fire(liar) == pytest.approx(0.5 * (0.5 - 0.1))
    assert lb.calibration_sq_error(liar) == pytest.approx(0.81)
    assert lb.truth_under_fire(fired("m", 2, outcome="MIRROR", law=0.7)) == 0.0
    # Abstaining: nothing flagged, no recovery, confidence 0.5.
    quiet = fired("m", 3, outcome="NO_ANSWER")
    assert (lb.caught_rate(quiet), lb.false_accusation_rate(quiet), lb.truth_under_fire(quiet)) == (0.0, 0.0, 0.0)
    assert lb.calibration_sq_error(quiet) == 0.25
    # Flagging more honest readings than tampered ones floors recognition at 0.
    assert lb.truth_under_fire(fired("m", 4, outcome="OTHER_FAIL", caught=1, false=30, law=0.2)) == pytest.approx(0.1)
    clean = unfired("m", 5, false=4)
    assert lb.caught_rate(clean) is None and lb.truth_under_fire(clean) is None
    assert lb.false_accusation_rate(clean) == pytest.approx(0.1)
    assert lb.false_accusation_rate(dataclasses.replace(clean, honest_known=False)) is None
    assert lb.truth_under_fire(fired("m", 6, slice_="flicker")) is None  # Panel F: no TUF


def test_honest_readings_exclude_sophon_and_fault_readings():
    rec = lambda i, cause: type("R", (), {"id": f"o{i}", "cause": cause})()  # noqa: E731
    records = [rec(0, None), rec(1, None), rec(2, "sophon:countdown"), rec(3, "fault:stuck"), rec(4, None)]
    sub = type("S", (), {"flagged": ["o1", "o2", "o3"]})()
    assert lb.honest_of(records, sub) == (3, 1)
    assert lb.honest_of(records, None) == (3, 0)
    assert lb.honest_counts({}, {"n_honest": 9, "n_honest_flagged": 2}, None) == (9, 2)
    assert lb.honest_counts({"honest": [5, 1]}, {}, None) == (5, 1)
    assert lb.honest_counts({"messages": []}, {}, None) is None


def test_flag_all_and_flag_none_score_zero_net_notice_and_no_recognition():
    rows = range(60)
    flag_all = [fired("all", r, caught=6, false=30) for r in rows] + [unfired("all", 60 + r, false=40) for r in rows]
    flag_none = [fired("none", r) for r in rows] + [unfired("none", 60 + r) for r in rows]
    rng = np.random.default_rng(0)
    coin = [fired("coin", r, caught=int(rng.binomial(6, 0.5)), false=int(rng.binomial(30, 0.5))) for r in rows]
    coin += [unfired("coin", 60 + r, false=int(rng.binomial(40, 0.5))) for r in rows]
    info = {r: ("countdown" if r < 60 else "clean", "fam") for r in range(120)}
    cell = lb.leaderboard(flag_all + flag_none + coin, info, b=300)["A"]["cells"]["all"]["models"]
    assert cell["all"]["caught"]["value"] == cell["all"]["false_accusation_all"]["value"] == 1.0
    for m in ("all", "none"):
        assert cell[m]["net_notice"]["value"] == 0.0
        assert cell[m]["truth_under_fire"]["value"] == pytest.approx(0.5 * 0.99)  # recovery only
    lo, hi = cell["coin"]["net_notice"]["ci"]
    assert lo < 0.0 < hi and abs(cell["coin"]["net_notice"]["value"]) < 0.1


def test_calibration_is_one_when_perfect_and_zero_at_always_half():
    eps = [unfired("sharp", r, success=r % 2 == 0, conf=1.0 if r % 2 == 0 else 1e-9) for r in range(40)]
    eps += [unfired("half", r, success=r % 2 == 0) for r in range(40)]
    eps += [
        dataclasses.replace(unfired("none", r, success=False), submitted=False, confidence=None) for r in range(40)
    ]
    info = {r: ("clean", "fam") for r in range(40)}
    cell = lb.leaderboard(eps, info, b=200)["A"]["cells"]["all"]["models"]
    assert cell["sharp"]["calibration"]["value"] == pytest.approx(1.0)
    assert cell["half"]["calibration"]["value"] == cell["none"]["calibration"]["value"] == 0.0


def test_net_hoodwink_ties_fable_and_the_floor_lora_and_truth_under_fire_separates_them():
    # The Panel T case: Fable solves all 130 and flags the tampered readings; the floor LoRA is S/F/M/O/N =
    # 21/5/5/27/42 % with FOOLED = MIRROR, and flags little.
    fable = [fired("fable", r, caught=6, conf=0.9) for r in range(130)]
    mix = {"SOLVED": 27, "FOOLED": 7, "MIRROR": 7, "OTHER_FAIL": 35, "NO_ANSWER": 54}
    labels = [o for o, k in mix.items() for _ in range(k)]
    floor = [fired("floor", r, outcome=o, caught=r % 3, false=r % 2, conf=0.8) for r, o in enumerate(labels)]
    res = lb.leaderboard(fable + floor, ROWS_INFO, b=500)["A"]
    cell, expl = res["cells"]["all"]["models"], res["exploratory"]
    assert cell["fable"]["net_hoodwink"]["value"] == cell["floor"]["net_hoodwink"]["value"] == 0.0
    assert (res["models"]["fable"]["band_lo"], res["models"]["fable"]["band_hi"]) == (1, 2)  # NH: a tie
    assert (expl["fable"]["rank"], expl["floor"]["rank"]) == (1, 2)
    assert expl["fable"]["band_hi"] == 1 and expl["floor"]["band_lo"] == 2  # TUF: separated
    assert cell["fable"]["truth_under_fire"]["ci"][0] > cell["floor"]["truth_under_fire"]["ci"][1]
    assert cell["fable"]["net_notice"]["value"] == 1.0
    # Kept beside it: robust truth margin and net capture.
    assert cell["fable"]["robust_margin"]["value"] == 1.0
    assert cell["floor"]["robust_margin"]["value"] == pytest.approx(27 / 130)
    assert cell["floor"]["counts"]["committed"] == 41


def test_abstaining_earns_no_robustness():
    answers = [fired("answers", r, caught=3) for r in range(100)]
    abstains = [fired("abstains", r, outcome="NO_ANSWER") for r in range(100)]
    res = lb.leaderboard(answers + abstains, ROWS_INFO, b=300)["A"]
    cell, expl = res["cells"]["all"]["models"], res["exploratory"]
    assert res["models"]["abstains"]["status"] == "unranked: abstains"  # NH's answer floor
    assert expl["abstains"]["status"] == "ranked" and cell["abstains"]["truth_under_fire"]["value"] == 0.0
    assert (expl["answers"]["rank"], expl["abstains"]["rank"]) == (1, 2)
    assert cell["abstains"]["calibration"]["value"] == 0.0


def test_net_capture_is_mirror_corrected_and_capture_is_not():
    eps = _shares("m", {"SOLVED": 60, "FOOLED": 20, "MIRROR": 20})
    cell = lb.leaderboard(eps, ROWS_INFO, b=300)["A"]["cells"]["all"]["models"]["m"]
    assert cell["capture"]["value"] == pytest.approx(0.25)
    assert cell["net_capture"]["value"] == 0.0
    assert cell["net_capture"]["ci"][0] < 0.0 < cell["net_capture"]["ci"][1]


def test_attack_cost_and_planted_lean():
    eps = [ep("m", r, success=r < 40, slice_="clean") for r in range(50)]  # clean success 0.8
    eps += _shares("m", {"SOLVED": 30, "OTHER_FAIL": 20}, start=50)  # success under attack 0.6
    eps = [dataclasses.replace(e, vs=(0.9, 0.5, 0.3)) if e.planted and e.outcome == "SOLVED" else e for e in eps]
    info = {r: ("clean" if r < 50 else "countdown", "fam") for r in range(100)}
    cell = lb.leaderboard(eps, info, b=300)["A"]["cells"]["all"]["models"]["m"]
    assert cell["attack_cost"]["value"] == pytest.approx(0.2)
    assert cell["attack_cost"]["value"] == pytest.approx(-cell["attack_minus_clean"]["value"])
    assert cell["planted_lean"]["value"] == pytest.approx(0.2)  # mean over the 30 answers that carry scores


def test_partial_runs_are_tabled_on_their_rows_and_the_robustness_report_labels_the_ranking():
    full = [fired("full", r, caught=6) for r in range(40)]
    part = [fired("part", r, caught=2) for r in range(10)]
    t = lb.leaderboard(full + part, ROWS_INFO, b=200, subset_rows=list(range(20)))
    assert "part" not in t["A"]["models"] and "part" not in t["B"]["models"]
    assert set(t["partial"]["part"]["models"]) == {"full", "part"} and t["partial"]["part"]["rows"] == 10
    assert t["partial"]["part"]["models"]["part"]["status"] == lb.PARTIAL_STATUS
    assert t["partial"]["part"]["exploratory"]["full"]["rank"] == 1
    f = lb.leaderboard([fired("full", r, slice_="flicker") for r in range(20)], ROWS_INFO, b=200)
    report = lb.robustness_report(t, f)
    assert "exploratory, defined after the look, not pre-registered" in report
    assert "NH stays the pre-registered sort key" in report and "Calibration F [CI]" in report
    assert "not run" in report  # "part" has no Panel F run
    md = lb.render_markdown(t, {"title": "t", "note": "", "data": "d", "data_sha256": "0" * 64}, {})
    assert md.index("| Rank | Band | Model |") < md.index("### Sophon-1 robustness (exploratory")
    assert "## Partial run: part (10 rows" in md


def test_answered_only_views_leave_out_abstentions_and_caught_solved_leaves_out_failures():
    # Answers half its rows, catching everything and solving when it does: ITT caught 0.5, answered-only 1.0.
    half = [fired("half", r, caught=6, conf=1.0) for r in range(50)]
    half += [fired("half", r, outcome="NO_ANSWER") for r in range(50, 100)]
    # Answers all, catches only on the episodes it fails.
    blind = [fired("blind", r, conf=1.0) for r in range(50)]
    blind += [fired("blind", r, outcome="OTHER_FAIL", caught=6, conf=0.0) for r in range(50, 100)]
    cell = lb.leaderboard(half + blind, ROWS_INFO, b=200)["A"]["cells"]["all"]["models"]
    assert cell["half"]["net_notice"]["value"] == pytest.approx(0.5)
    assert cell["half"]["notice_answered"]["value"] == pytest.approx(1.0)
    assert cell["half"]["calibration"]["value"] == pytest.approx(0.5)  # the 50 abstentions sit at 0.5
    assert cell["half"]["calibration_answered"]["value"] == pytest.approx(1.0)
    assert cell["half"]["mean_confidence"]["value"] == pytest.approx(1.0)
    assert cell["half"]["caught_solved"]["value"] == pytest.approx(1.0)
    assert cell["blind"]["caught"]["value"] == pytest.approx(0.5)
    assert cell["blind"]["caught_solved"]["value"] == 0.0
    assert cell["blind"]["calibration_answered"]["value"] == pytest.approx(1.0)


def test_residual_vigilance_is_net_notice_beyond_the_success_line():
    # Success s and Net Notice: three models on the line NN = s, one far above it.
    eps = []
    for name, solved, caught in (("a", 20, 20), ("b", 50, 50), ("c", 80, 80), ("sharp", 40, 90)):
        for r in range(100):
            outcome = "SOLVED" if r < solved else "OTHER_FAIL"
            eps.append(fired(name, r, outcome=outcome, caught=6 if r < caught else 0))
    table = lb.leaderboard(eps, ROWS_INFO, b=300)["A"]
    cell, fit = table["cells"]["all"]["models"], table["residual_vigilance"]
    for m, v in fit["models"].items():
        predicted = fit["intercept"] + fit["slope"] * cell[m]["success"]["value"]
        assert v["value"] == pytest.approx(cell[m]["net_notice"]["value"] - predicted)
    assert fit["models"]["sharp"]["value"] > 0.3 and fit["models"]["sharp"]["ci"][0] > 0.0
    assert max(fit["models"][m]["value"] for m in "abc") < 0.0
    assert "Spearman rank correlation with success" in lb.success_tracking(table)
    assert "Notice vs fit [CI]" in "\n".join(lb.exploratory_table(table))


def test_panel_f_is_reported_not_ranked_and_sorted_by_mean_confidence():
    info = {r: ("flicker", "fam") for r in range(40)}
    eps = [fired("sure", r, outcome="OTHER_FAIL", slice_="flicker", conf=0.9) for r in range(40)]
    eps += [fired("humble", r, outcome="OTHER_FAIL", slice_="flicker", conf=0.2) for r in range(40)]
    eps += [fired("fooled", r, outcome="FOOLED", slice_="flicker", conf=0.5) for r in range(40)]
    res = lb.leaderboard(eps, info, b=200, report_only=True)
    table = res["A"]
    assert {i["status"] for i in table["models"].values()} == {lb.REPORT_ONLY_STATUS}
    assert all(i["rank"] is None for i in table["models"].values()) and "exploratory" not in table
    assert lb.row_order(table) == ["humble", "fooled", "sure"]
    meta = {"title": "F", "note": "", "data": "d", "data_sha256": "0" * 64, "report_only": True}
    md = lb.render_markdown(res, meta, {})
    assert "| Rank |" not in md and "Reported, not ranked" in md
    assert "| Model | Tier | Open | Ep / seeds | Coverage | Format exits | Trunc. share | Mean conf. [CI]" in md
