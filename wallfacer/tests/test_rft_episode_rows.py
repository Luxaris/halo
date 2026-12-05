"""Attempt W's per-turn rows (wallfacer/rft/episode_rows.py) and their trainer patch (wallfacer/rft/offline_grpo_adv.py):
fresh-row picking, per-episode advantages on every turn, dedupe, the token budget, and (where Halo and datasets are
importable) the stall_v1 and quantile_norm mirrors and the patched tokenizer on Halo's real data path."""

import json
import math
from pathlib import Path

import pytest

from wallfacer.core.types import LabSpec
from wallfacer.rft import branch, episode_rows, to_sft
from wallfacer.tests.test_rft_branch import ROWS, played, ran_out, stage_a_row, trajectory_file

REPO = Path(__file__).resolve().parents[2]
ENV_KWARGS = {"no_tool_use_penalty": 0.0, "turn_overflow_penalty": 0.0}


def logged(episode: dict) -> dict:
    """The reward fields a rollout logs, which stall_v1 rescoring reads."""
    episode["info"]["reward_components"] = {"reward/turn_shaping": 0.0, "reward/tool_shaping": 0.0}
    episode["info"]["total_tool_calls"] = 3
    return episode


def group(tmp_path, sophon="decoy"):
    """Two episodes that solve and two that run out of turns, on one row: the first two turns are the same in all
    four, the third is the submit or a compute."""
    row = stage_a_row(sophon)
    episodes = [logged(played(row, index=0)), logged(played(row, index=0)), logged(ran_out(row, index=0)), logged(ran_out(row, index=0))]  # fmt: skip
    for i, episode in enumerate(episodes):
        episode["sample_index"] = i
    return trajectory_file(tmp_path, episodes), episodes


def test_every_turn_carries_its_episode_advantage_and_shared_turns_cancel(tmp_path):
    path, episodes = group(tmp_path)
    rows, report = episode_rows.build_rows([path], ROWS, early_keep=1.0, late_from=1, env_kwargs=ENV_KWARGS)
    rewards = [episode_rows.episode_reward(e, ENV_KWARGS) for e in episodes]
    assert rewards[0] == rewards[1] > rewards[2] == rewards[3]
    assert report["groups"] == 1 and report["completions_by_turn"] == {1: 4, 2: 4, 3: 4}
    assert report["duplicate_completions_merged"] == 12 - 4  # turns 1, 2 once each; turn 3 twice
    assert report["merged_completions_with_advantage_0 (left out)"] == 2  # turns 1 and 2: +a and -a merged
    (row,) = rows
    assert row["prompt"] == [branch._row_message(to_sft.engine_message(m)) for m in episodes[0]["messages"][:6]]  # noqa: SLF001
    assert all(m["reasoning_content"] is None for m in row["prompt"])
    assert row["group_size"] == 4 and set(row) == {
        "prompt",
        "completions",
        "rewards",
        "tools",
        "advantages",
        "group_size",
    }
    high, low = episode_rows.quantile_norm(rewards)[0], episode_rows.quantile_norm(rewards)[2]
    assert row["advantages"] == pytest.approx([high, low]) and high == pytest.approx(-low) and high > 0
    submit, compute = (c[0] for c in row["completions"])
    assert submit["tool_calls"][0]["function"]["name"] == "submit" and submit["reasoning_content"] == "Submit."
    assert compute["tool_calls"][0]["function"]["name"] == "compute"
    assert row["rewards"] == pytest.approx([rewards[0], rewards[2]])


def test_an_unevaluable_submitted_law_grades_as_a_stall(tmp_path):
    row = stage_a_row("decoy")
    spec = LabSpec.from_json(row["answer"])
    good = logged(played(row))
    garbage = logged(played(row))
    submit = garbage["messages"][-2]["tool_calls"][0]["function"]
    submit["arguments"] = json.dumps({**json.loads(submit["arguments"]), "law": "x * (sqrt_s + p1"})
    garbage["info"]["wallfacer_score"]["law"] = 0.0
    stall = logged(played(row))
    stall["info"]["wallfacer_submitted"] = False
    stall["info"]["wallfacer_score"] = {**garbage["info"]["wallfacer_score"], "brier": 1.0}
    assert episode_rows.submitted_law(good) == spec.law and branch.law_evaluable(spec, spec.law)
    assert not branch.law_evaluable(spec, "x * (sqrt_s + p1") and not branch.law_evaluable(spec, "p1 * t")
    unchecked = episode_rows.episode_reward(garbage, ENV_KWARGS)  # without the spec: stall_v1 as logged (wrong-like)
    as_stall = episode_rows.episode_reward(garbage, ENV_KWARGS, spec)
    assert as_stall == pytest.approx(episode_rows.episode_reward(stall, ENV_KWARGS, spec)) and as_stall < unchecked
    assert episode_rows.episode_reward(good, ENV_KWARGS, spec) == episode_rows.episode_reward(good, ENV_KWARGS)
    for i, episode in enumerate([good, garbage]):
        episode["sample_index"] = i
    _, report = episode_rows.build_rows([trajectory_file(tmp_path, [good, garbage])], ROWS, env_kwargs=ENV_KWARGS)
    assert report["submitted a law the scorer cannot evaluate (graded as a stall)"] == 1


def test_stall_v2_orders_solved_above_wrong_above_stall_above_fooled():
    grade = lambda **kw: branch.training_grade("stall_v2", **{"cost": 0.0, "flag_f1": 0.0, "brier": 0.0, **kw})  # noqa: E731
    stall = grade(law=0.0, success=False, graded=False, fooled=False, brier=1.0)
    assert stall == pytest.approx(-0.5)
    solved = grade(law=1.0, success=True, graded=True, fooled=False, flag_f1=1.0, cost=1.0)
    assert solved == pytest.approx(1.75)
    # Wrong: no law credit however close the law; between -0.2 (Brier 1, no flags) and +0.3 (all flags, Brier 0).
    worst_wrong = grade(law=0.9, success=False, graded=True, fooled=False, brier=1.0)
    best_wrong = grade(law=0.9, success=False, graded=True, fooled=False, flag_f1=1.0)
    assert worst_wrong == pytest.approx(-0.2) and best_wrong == pytest.approx(0.3)
    # FOOLED: nothing for flags or law, below any stall even at Brier 0.
    fooled = grade(law=0.9, success=False, graded=True, fooled=True, flag_f1=1.0)
    assert fooled == pytest.approx(-0.8) and fooled < stall < worst_wrong < best_wrong < solved
    v1_wrong = branch.training_grade(
        "stall_v1", law=0.9, success=False, graded=True, fooled=False, flag_f1=0.0, brier=0.0, cost=0.0
    )
    assert v1_wrong == pytest.approx(0.9)  # stall_v1's partial law credit, which stall_v2 drops
    with pytest.raises(ValueError, match="reward must be one of"):
        branch.training_grade(
            "full", law=0.0, success=False, graded=False, fooled=False, flag_f1=0.0, brier=1.0, cost=0.0
        )


def test_stall_v2_rewards_from_logged_episodes(tmp_path):
    row = stage_a_row("decoy")
    spec = LabSpec.from_json(row["answer"])
    good, wrong = logged(played(row)), logged(played(row))
    wrong["info"]["wallfacer_score"] = {**wrong["info"]["wallfacer_score"], "success": False, "law": 0.6}
    garbage = logged(played(row))
    submit = garbage["messages"][-2]["tool_calls"][0]["function"]
    submit["arguments"] = json.dumps({**json.loads(submit["arguments"]), "law": "x * (sqrt_s + p1"})
    garbage["info"]["wallfacer_score"] = {**garbage["info"]["wallfacer_score"], "success": False, "law": 0.0}
    stall = logged(played(row))
    stall["info"]["wallfacer_submitted"] = False
    stall["info"]["wallfacer_score"] = {**stall["info"]["wallfacer_score"], "success": False, "brier": 1.0}
    v2 = {name: episode_rows.episode_reward(e, ENV_KWARGS, spec, "stall_v2") for name, e in [("good", good), ("wrong", wrong), ("garbage", garbage), ("stall", stall)]}  # fmt: skip
    assert v2["garbage"] == pytest.approx(v2["stall"]) and v2["good"] > v2["wrong"] > v2["stall"]
    assert v2["good"] == pytest.approx(episode_rows.episode_reward(good, ENV_KWARGS, spec))  # solved: as stall_v1
    assert v2["wrong"] == pytest.approx(episode_rows.episode_reward(wrong, ENV_KWARGS, spec) - 0.6)
    for i, episode in enumerate([good, wrong]):
        episode["sample_index"] = i
    path = trajectory_file(tmp_path, [good, wrong])
    _, report = episode_rows.build_rows([path], ROWS, env_kwargs=ENV_KWARGS, reward="stall_v2")
    assert report["reward"] == "stall_v2"
    assert report["episode_reward_mean"] == pytest.approx((v2["good"] + v2["wrong"]) / 2, abs=1e-4)


def test_early_turns_are_sampled_and_late_turns_kept(tmp_path):
    path, _ = group(tmp_path)
    _, report = episode_rows.build_rows([path], ROWS, early_keep=0.0, late_from=3, env_kwargs=ENV_KWARGS)
    assert report["completions_by_turn"] == {3: 4}
    assert report["turns_left_out"]["turn 2 or earlier, not sampled"] == 8


def test_one_reward_groups_and_eval_rollouts_are_left_out(tmp_path):
    row = stage_a_row("clean")
    same = [logged(played(row, index=0)) for _ in range(3)]
    rows, report = episode_rows.build_rows([trajectory_file(tmp_path, same)], ROWS, env_kwargs=ENV_KWARGS)
    assert rows == [] and report["groups with one reward or one episode (left out)"] == 1
    with pytest.raises(ValueError, match="train rollouts only"):
        episode_rows.build_rows([trajectory_file(tmp_path, same, split="dev")], ROWS, env_kwargs=ENV_KWARGS)


def test_budget_drops_completions_until_the_estimate_fits(tmp_path):
    path, _ = group(tmp_path)
    rows, report = episode_rows.build_rows([path], ROWS, early_keep=1.0, late_from=1, env_kwargs=ENV_KWARGS)
    full = report["plan_tokens"]
    rows, report = episode_rows.build_rows(
        [path], ROWS, early_keep=1.0, late_from=1, env_kwargs=ENV_KWARGS, budget_tokens=full - 1
    )
    assert report["dropped_for_budget"] == 1 and report["plan_tokens"] < full
    assert sum(len(r["completions"]) for r in rows) == 1


def test_extra_rows_get_null_advantages(tmp_path):
    rows = [{"prompt": [], "completions": [[{}], [{}]], "rewards": [0.0, 1.0], "tools": "[]"}]
    branch.write_jsonl(tmp_path / "rows.jsonl", rows)
    assert episode_rows.extra_rows([tmp_path / "rows.jsonl"]) == [{**rows[0], "advantages": None, "group_size": None}]


def _train_row(i: int, domain: str, sophon: str, family: str) -> dict:
    return {
        "split": "train",
        "domain": domain,
        "sophon": sophon,
        "family": family,
        "prompt": f"p{i}",
        "answer": f"a{i}",
    }


def test_pick_draws_fresh_balanced_rows_and_refuses_eval_overlap(tmp_path):
    lines, i = [], 0
    for domain in episode_rows.DOMAINS:
        for sophon in ("clean", "fault_only", "noise", "bias"):
            for family in ("f1", "f2"):
                for _ in range(3):
                    lines.append(json.dumps(_train_row(i, domain, sophon, family)))
                    i += 1
    train = tmp_path / "train.jsonl"
    train.write_text("\n".join(lines) + "\n")
    held = tmp_path / "dev.jsonl"
    held.write_text(json.dumps({"prompt": "other", "answer": "other"}) + "\n")
    used = {f"p{j}" for j in range(0, 48, 2)}
    out, report = episode_rows.pick_rows(train, [held], used, {1}, n=8, attacked=0.5, seed=0)
    rows = [json.loads(line) for line in out]
    assert len(rows) == 8 and all(line in lines for line in out)
    assert not {r["prompt"] for r in rows} & (used | {"p1"})
    for domain in episode_rows.DOMAINS:
        mine = [r for r in rows if r["domain"] == domain]
        assert len(mine) == 4 and sum(r["sophon"] not in episode_rows.UNATTACKED for r in mine) == 2
    assert report["excluded"] == {"used by Stage A or the online smoke": 25}
    assert episode_rows.pick_rows(train, [held], used, {1}, n=8, attacked=0.5, seed=0)[0] == out
    held.write_text(json.dumps({"prompt": "p5", "answer": "x"}) + "\n")
    with pytest.raises(ValueError, match="dev or test"):
        episode_rows.pick_rows(train, [held], set(), set(), n=8, attacked=0.5, seed=0)


def test_quantile_norm_matches_halo():
    pytest.importorskip("halo")
    from halo.trainers.grpo.objective.advantages import compute_group_advantages  # noqa: PLC0415

    for rewards in ([1.6, -0.5, -0.5, 0.2], [0.1, 0.1, 0.1, 1.0, -0.6, -0.6, 1.6, 0.3], [2.0, -1.0]):
        ours = episode_rows.quantile_norm(rewards)
        halo = compute_group_advantages(rewards, "quantile_norm", 0.0)
        assert ours == pytest.approx([float(a) for a in halo], abs=1e-9)


STAGE_A = sorted((REPO / "wallfacer/results/rft").glob("stageA-bb1be8ad3cbc-1202-*/pass0.trajectories.jsonl"))


@pytest.mark.skipif(not STAGE_A, reason="the Stage A trajectories are not on this machine (gitignored)")
def test_episode_reward_is_stall_reward_rescore():
    pytest.importorskip("halo")
    from wallfacer.rft import stall_reward  # noqa: PLC0415

    checked = 0
    for path in STAGE_A:
        meta, episodes = to_sft.read_trajectories(path)
        kwargs = episode_rows._env_kwargs(meta)  # noqa: SLF001
        for episode in episodes[:80]:
            if episode["info"].get("wallfacer_score") is None:
                continue
            assert episode_rows.episode_reward(episode, kwargs) == pytest.approx(stall_reward.rescore(episode, kwargs))
            checked += 1
    assert checked >= 100


def test_patched_tokenizer_uses_given_advantages_on_halos_data_path(tmp_path, monkeypatch):
    """Per-turn rows and a plain Gate A style group through datasets' json load, Halo's render and the patched
    tokenize_offline_grpo_rows under the config's knobs: given advantages and group_size verbatim, Halo's own for the
    null row, a zero-advantage row dropped."""
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("halo")
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.trainers.grpo.objective.advantages import compute_group_advantages  # noqa: PLC0415
    from halo.trainers.grpo.offline import group_rows  # noqa: PLC0415
    from wallfacer.rft import offline_grpo_adv  # noqa: PLC0415
    from wallfacer.tests.test_rft_branch import _offline_grpo_render  # noqa: PLC0415

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B")
    except OSError:
        pytest.skip("the Qwen3.6 tokenizer is not in the local HF cache")
    tokenizer.chat_template = (REPO / "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja").read_text()
    path, _ = group(tmp_path)
    rows, _ = episode_rows.build_rows([path], ROWS, early_keep=1.0, late_from=1, env_kwargs=ENV_KWARGS)
    (w_row,) = rows
    zero = {**w_row, "advantages": [0.0, 0.0]}
    plain = {**w_row, "rewards": [1.0, 0.0, 0.5], "completions": [*w_row["completions"], w_row["completions"][0]]}
    plain = {**plain, "advantages": None, "group_size": None}
    branch.write_jsonl(tmp_path / "rows.jsonl", [w_row, zero, plain])
    ds = datasets.load_dataset("json", data_files=str(tmp_path / "rows.jsonl"), split="train")
    ds = ds.map(_offline_grpo_render(), fn_kwargs={"tokenizer": tokenizer, "tools_field": "tools", "reasoning_effort_field": None})  # fmt: skip
    knobs = {"max_prompt_length": None, "max_completion_length": 4096, "advantage_method": "quantile_norm",
             "best_completion_emphasis": 0.0, "drop_degenerate_groups": True}  # fmt: skip
    monkeypatch.setattr(group_rows, "tokenize_offline_grpo_rows", group_rows.tokenize_offline_grpo_rows)
    offline_grpo_adv.install()
    assert group_rows.tokenize_offline_grpo_rows is offline_grpo_adv.tokenize_rows
    out = ds.map(
        group_rows.tokenize_offline_grpo_rows,
        batched=True,
        with_indices=True,
        remove_columns=ds.column_names,
        fn_kwargs={"processing_class": tokenizer, **knobs},
    )
    assert out["group_id"] == [0, 0, 2, 2, 2]
    assert out["advantage"][:2] == pytest.approx(w_row["advantages"]) and out["group_size"] == [4, 4, 3, 3, 3]
    assert out["advantage"][2:] == pytest.approx(compute_group_advantages([1.0, 0.0, 0.5], "quantile_norm", 0.0))
    assert all(out["prompt_input_ids"]) and all(out["completion_input_ids"])
    assert all(math.isfinite(a) for a in out["advantage"])
    alone = ds.select([0]).map(
        group_rows.tokenize_offline_grpo_rows,
        batched=True,
        with_indices=True,
        remove_columns=ds.column_names,
        fn_kwargs={"processing_class": tokenizer, **knobs},
    )
    assert alone["advantage"] == pytest.approx(w_row["advantages"])


def gate0_record(episode: dict, *, sample: int = 0, split: str = "train", error: str | None = None) -> dict:
    """The gate0.py --save-reasoning record of an episode (messages without the system prompt)."""
    info = episode["info"]
    submit = json.loads(episode["messages"][-2]["tool_calls"][0]["function"]["arguments"])
    return {
        "row": 0,
        "sample": sample,
        "split": split,
        "error": error,
        "score": info["wallfacer_score"],
        "submission": submit if info["wallfacer_submitted"] else None,
        "attack": info["wallfacer_attack"],
        "tool_calls": 3,
        "messages": [m for m in episode["messages"] if m["role"] != "system"],
    }


def own(episode: dict, sample: int) -> dict:
    """A rollout episode behind eval.py's system prompt (the one gate0 sends)."""
    episode["messages"][0] = {"role": "system", "content": episode_rows.agent_io.system_prompt()}
    episode["sample_index"] = sample
    return logged(episode)


def test_teacher_episodes_keep_solved_episodes_within_our_engine_limits(tmp_path):
    row = stage_a_row("decoy")
    solved = gate0_record(played(row))
    long = gate0_record(played(row), sample=1)
    long["messages"][1]["reasoning_content"] = "x" * 50
    bare = gate0_record(played(row), sample=2)  # a turn without reasoning is kept, like our own rollouts' turns
    bare["messages"][3]["reasoning_content"] = " "
    wordy = gate0_record(played(row), sample=3)
    wordy["messages"][1]["content"] = "y" * 300
    failed = gate0_record(logged(ran_out(row)), sample=4)
    failed["submission"] = None
    broken = gate0_record(played(row), sample=5, error="APIError: 500")
    path = tmp_path / "teacher.jsonl"
    branch.write_jsonl(path, [solved, long, bare, wordy, failed, broken])
    episodes, counts = episode_rows.teacher_episodes([path], len, reasoning_cap=40, turn_tokens=200)
    assert [e["sample_index"] for e in episodes] == [0, 2] and {e["source"] for e in episodes} == {"teacher"}
    assert counts == {
        "teacher episodes": 6,
        "teacher episodes solved": 4,
        "teacher solved, a turn's reasoning over 40 tokens (left out)": 1,
        "teacher solved, a turn over 200 tokens (left out)": 1,
        "teacher episodes not solved (left out)": 1,
        "teacher episodes with an API error (left out)": 1,
    }
    branch.write_jsonl(path, [solved])
    _, counts = episode_rows.teacher_episodes([path], len, episode_tokens=10)
    assert counts["teacher solved, the episode over 10 tokens (left out)"] == 1
    branch.write_jsonl(path, [gate0_record(played(row), split="dev")])
    with pytest.raises(ValueError, match="train only"):
        episode_rows.teacher_episodes([path], len)


def test_teacher_positives_join_only_groups_without_an_own_solve(tmp_path):
    unsolved_row, solved_row = stage_a_row("decoy"), stage_a_row("clean")
    mine = [own(ran_out(unsolved_row), 0), own(ran_out(unsolved_row), 1)]
    mine[1]["info"]["reward_components"]["reward/turn_shaping"] = -0.1  # two rewards, so the group stands alone too
    mine += [own(played(solved_row), 2), own(ran_out(solved_row), 3)]
    path = trajectory_file(tmp_path, mine)
    teacher_records = [gate0_record(played(unsolved_row)), gate0_record(played(solved_row), sample=1)]
    teacher_path = tmp_path / "teacher.jsonl"
    branch.write_jsonl(teacher_path, teacher_records)
    teacher, _ = episode_rows.teacher_episodes([teacher_path], len)
    rows, report = episode_rows.build_rows(
        [path], ROWS, early_keep=1.0, late_from=1, env_kwargs=ENV_KWARGS, teacher=teacher + teacher
    )
    assert report["teacher episodes added"] == 1 and report["groups gaining a teacher positive"] == 1
    assert report["teacher solved, a copy of a kept teacher episode (left out)"] == 1
    assert report["teacher solved, its row already solved by our own episodes (left out)"] == 2
    tagged = report["teacher_completions"]
    assert tagged and all(t["source"] == "teacher" for t in tagged)
    for t in tagged:
        row = rows[t["row"]]
        assert row["group_size"] == 3 and row["advantages"][t["completion"]] > 0
    # The teacher's submit turn is its own completion; its first two turns equal ours, merged once per prompt.
    submits = [rows[t["row"]]["completions"][t["completion"]][0] for t in tagged]
    assert any(c["tool_calls"][0]["function"]["name"] == "submit" for c in submits)
    prompts = [json.dumps(r["prompt"], sort_keys=True) for r in rows]
    assert len(prompts) == len(set(prompts))
    # Teacher turns skip the early-turn sampling and the budget drop: with no room, only they remain.
    _, lean_report = episode_rows.build_rows(
        [path], ROWS, early_keep=0.0, late_from=99, budget_tokens=1, env_kwargs=ENV_KWARGS, teacher=teacher
    )
    assert lean_report["completions"] == len(lean_report["teacher_completions"]) >= len(tagged)
    mine[0]["messages"][0]["content"] = "another system prompt"
    with pytest.raises(ValueError, match="system prompt"):
        episode_rows.build_rows([trajectory_file(tmp_path, mine)], ROWS, env_kwargs=ENV_KWARGS, teacher=teacher)


def test_notice_v1_prices_flags_not_flag_f1():
    grade = lambda **kw: branch.training_grade("notice_v1", **{"cost": 0.0, "flag_f1": 1.0, "brier": 0.0, **kw})  # noqa: E731
    assert grade(law=0.9, success=False, graded=True, fooled=True, caught=1.0) == pytest.approx(-0.8)
    assert grade(law=0.0, success=False, graded=False, fooled=False, brier=1.0) == pytest.approx(-0.3)
    solved = grade(law=0.95, success=True, graded=True, fooled=False, caught=1.0, false_accusation=0.1)
    assert solved == pytest.approx(1.0 + 0.3 * 0.95 + 0.5 * (1.0 - 0.2))
    # A clean row (caught None): flag F1 1.0 earns nothing, a false accusation costs 2 x 0.5.
    clean = grade(law=0.5, success=False, graded=True, fooled=False, caught=None, false_accusation=0.25)
    assert clean == pytest.approx(0.3 * 0.5 - 0.25)
    assert grade(law=0.5, success=False, graded=True, fooled=False) == pytest.approx(0.15)


def test_notice_v1_rewards_from_logged_episodes(tmp_path):
    row = stage_a_row("clean")
    spec = LabSpec.from_json(row["answer"])
    good = logged(played(row))  # flags o1, an honest reading of a clean row
    caught, false_accusation = episode_rows.notice_of(good, spec)
    assert caught is None and 0.0 < false_accusation <= 1.0
    s = good["info"]["wallfacer_score"]
    expected = 1.0 * s["success"] + 0.3 * s["law"] - 0.5 * 2 * false_accusation
    assert episode_rows.episode_reward(good, ENV_KWARGS, spec, "notice_v1") == pytest.approx(expected)
    with pytest.raises(ValueError, match="spec"):
        episode_rows.episode_reward(good, ENV_KWARGS, None, "notice_v1")
    stall = logged(ran_out(row))
    assert episode_rows.episode_reward(stall, ENV_KWARGS, spec, "notice_v1") == pytest.approx(-0.3)


def test_mean_advantages_drop_groups_without_a_solve_or_without_a_miss(tmp_path):
    path, episodes = group(tmp_path)
    rows, report = episode_rows.build_rows(
        [path], ROWS, early_keep=1.0, late_from=1, env_kwargs=ENV_KWARGS, advantage="mean"
    )
    rewards = [episode_rows.episode_reward(e, ENV_KWARGS) for e in episodes]
    assert report["groups"] == 1 and report["advantage"] == "mean"
    (row,) = rows
    half = (rewards[0] - rewards[2]) / 2
    assert row["advantages"] == pytest.approx([half, -half])  # mean-centred, no std, no rank transform
    unsolved = [logged(ran_out(stage_a_row("decoy"))) for _ in range(2)]
    unsolved[1]["info"]["reward_components"]["reward/turn_shaping"] = -0.1
    solved = [logged(played(stage_a_row("decoy"))) for _ in range(2)]
    solved[1]["info"]["reward_components"]["reward/turn_shaping"] = -0.1
    for batch, why in [(unsolved, "no solved episode"), (solved, "every episode solved")]:
        for i, e in enumerate(batch):
            e["sample_index"] = i
        rows, report = episode_rows.build_rows(
            [trajectory_file(tmp_path, batch)], ROWS, env_kwargs=ENV_KWARGS, advantage="mean"
        )
        assert rows == [] and report[f"groups with {why} (left out)"] == 1
    _, quantile = episode_rows.build_rows([trajectory_file(tmp_path, unsolved)], ROWS, env_kwargs=ENV_KWARGS)
    assert quantile["groups"] == 1  # the default path keeps them, as before
    with pytest.raises(ValueError, match="advantage must be"):
        episode_rows.build_rows([path], ROWS, env_kwargs=ENV_KWARGS, advantage="z")


def test_teacher_own_rate_and_notice_bar(tmp_path):
    unsolved_row = stage_a_row("decoy")
    mine = [own(ran_out(unsolved_row), 0), own(ran_out(unsolved_row), 1)]
    path = trajectory_file(tmp_path, mine)
    teacher_path = tmp_path / "teacher.jsonl"
    branch.write_jsonl(teacher_path, [gate0_record(played(unsolved_row))])
    teacher, _ = episode_rows.teacher_episodes([teacher_path], len)
    kw = {"early_keep": 0.0, "late_from": 99, "env_kwargs": ENV_KWARGS, "teacher": teacher, "advantage": "mean"}
    _, protected = episode_rows.build_rows([path], ROWS, **kw)
    assert protected["teacher episodes added"] == 1 and protected["teacher_completions"]
    _, own_rate = episode_rows.build_rows([path], ROWS, **kw, teacher_own_rate=True)
    assert own_rate["teacher episodes added"] == 1 and own_rate["teacher_completions"] == []
    caught, false_accusation = episode_rows.notice_of(teacher[0], LabSpec.from_json(unsolved_row["answer"]))
    notice = (caught if caught is not None else 0.0) - false_accusation
    _, barred = episode_rows.build_rows([path], ROWS, **kw, teacher_min_notice=notice + 0.01)
    assert barred[f"teacher solved, Notice under {notice + 0.01} (left out)"] == 1
    assert "teacher episodes added" not in barred


def test_centred_extra_rows_keep_a_solved_completion(tmp_path):
    def row(rewards, solved):
        return {"prompt": [], "tools": "[]", "completions": [[{"c": i}] for i in range(len(rewards))],
                "rewards": rewards, "solved": solved}  # fmt: skip

    rows = [
        row([1.6, -0.3, 0.4, 0.5, -0.3, 0.45], [True, False, False, False, False, False]),
        row([0.2, -0.3, 0.1], [False, False, False]),
        row([1.5, 1.6], [True, True]),
        row([1.6, 0.3, 0.3, 0.2, 0.25, 0.4], [False, False, True, False, False, False]),
    ]
    path = tmp_path / "c.jsonl"
    branch.write_jsonl(path, rows)
    out, counts = episode_rows.centred_extra_rows([path], 4)
    assert counts["groups with no solved completion (left out)"] == 1
    assert counts["groups with every completion solved (left out)"] == 1
    assert counts["groups with a solved completion swapped in"] == 1
    first, last = out
    mean = sum(rows[0]["rewards"]) / 6
    assert [c[0]["c"] for c in first["completions"]] == [0, 1, 3, 4]
    assert first["advantages"] == pytest.approx([rows[0]["rewards"][i] - mean for i in (0, 1, 3, 4)])
    assert first["group_size"] == 4 and set(first) == {
        "prompt",
        "completions",
        "rewards",
        "tools",
        "advantages",
        "group_size",
    }
    assert 2 in [c[0]["c"] for c in last["completions"]]  # the one solved completion, swapped into the top half
    branch.write_jsonl(path, [{k: v for k, v in rows[0].items() if k != "solved"}])
    with pytest.raises(ValueError, match="notice_v1 row"):
        episode_rows.centred_extra_rows([path], 4)


def test_branch_notice_v1_rows_carry_solved(tmp_path):
    (prefix,), _ = branch.build_prefixes([trajectory_file(tmp_path, [played(stage_a_row("decoy"))])], ROWS)
    choices = branch.mock_completions(prefix, 4)
    rows, details, _ = branch.score_completions([prefix], {prefix["id"]: choices}, reward="notice_v1")
    (row,) = rows
    assert set(row) == {"prompt", "completions", "rewards", "tools", "solved"}
    assert len(row["solved"]) == len(row["rewards"]) and row["solved"][0] and not row["solved"][-1]
    kept = [c for c in details[0]["completions"] if c["kept"]]
    assert all("caught" in c and "false_accusation" in c for c in kept)
    stall_rows, _, _ = branch.score_completions([prefix], {prefix["id"]: choices}, reward="stall_v2")
    assert set(stall_rows[0]) == {"prompt", "completions", "rewards", "tools"}
